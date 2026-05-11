import json
import shutil
import uuid
from json.decoder import JSONDecodeError
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from haystack_api import structlog_config
from haystack_api.config import FILE_UPLOAD_PATH
from haystack_api.controller.utils import as_form
from haystack_api.errors import RequestValidationError
from haystack_api.schema import CssSelectorParams
from haystack_api.tasks import index_files, index_urls
from haystack_api.utils import DOCUMENT_INDEXING_PIPELINE, INDEXING_PIPELINE

router = APIRouter()


@as_form
class PreprocessorParams(BaseModel):
    remove_substrings: Optional[str] = None
    chunking_strategy: Optional[str] = None
    split_by: Optional[str] = None
    split_length: Optional[int] = None
    split_overlap: Optional[int] = None
    split_respect_sentence_boundary: Optional[bool] = None
    # MarkdownHeaderSplitter params
    secondary_split: Optional[str] = None
    keep_headers: Optional[bool] = None
    split_threshold: Optional[int] = None
    # RecursiveDocumentSplitter params
    separators: Optional[str] = None
    split_unit: Optional[str] = None


def _parse_json_field(raw: str, field_name: str, expected_type: type):
    type_name = expected_type.__name__
    try:
        value = json.loads(raw)
    except JSONDecodeError as e:
        raise RequestValidationError(
            original_error=(
                f"The {field_name} field must be a valid JSON-stringified {type_name} or None. " f"Error: {str(e)}"
            )
        )
    if value is None:
        return expected_type()
    if not isinstance(value, expected_type):
        raise RequestValidationError(
            original_error=(
                f"The {field_name} field must be a valid JSON-stringified {type_name} or None, "
                f"got {type(value).__name__}."
            )
        )
    return value


def _persist_and_build_metas(
    files: List[UploadFile], uuids: List[str], tags: List[str], meta: dict
) -> tuple[List[Path], List[dict]]:
    file_paths: List[Path] = []
    file_metas: List[dict] = []
    base_meta = dict(meta)
    base_meta["tags"] = tags

    for i, file in enumerate(files):
        try:
            file_path = Path(FILE_UPLOAD_PATH) / f"{uuid.uuid4().hex}_{file.filename}"
            with file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            file_paths.append(file_path)

            file_meta = base_meta.copy()
            file_meta["source"] = file.filename
            file_meta["embedded"] = False
            file_meta["uuid"] = uuids[i]
            file_metas.append(file_meta)
        finally:
            file.file.close()

    return file_paths, file_metas


@router.post("/ingest")
async def ingest(
    files: List[UploadFile] = File(default=[]),
    urls: str = Form("[]"),
    uuids: str = Form("[]"),
    tags: str = Form("[]"),
    meta: str = Form("null"),
    institution_id: str = Form(""),
    collection_name: str = Form(""),
    css_selectors: str = Form("null"),
    preprocessor_params: PreprocessorParams = Depends(PreprocessorParams.as_form),
):
    """
    Unified ingestion endpoint. Accepts EITHER `files` (multipart binaries) OR `urls`
    (JSON-stringified list of strings) in a single request — not both.

    :param files: Files to upload. Mutually exclusive with `urls`.
    :param urls: JSON-stringified list of URLs to scrape. Mutually exclusive with `files`.
    :param uuids: JSON-stringified list; must match the count of sources.
    :param tags: JSON-stringified list of tags applied to every source.
    :param meta: JSON-stringified dict of extra metadata (file-input only; ignored for URLs).
    :param institution_id: Required. Combined with `collection_name` to form the index name.
    :param collection_name: Required. Combined with `institution_id` to form the index name.
    :param css_selectors: JSON-stringified list of {action, selector} dicts. URL-input only.
    :param preprocessor_params: Chunking + cleaning params (form-encoded).
    """
    try:
        if not (institution_id and collection_name):
            raise RequestValidationError(original_error="The institution_id and/or collection_name are absent.")

        urls_list = _parse_json_field(urls, "urls", list)
        uuids_list = _parse_json_field(uuids, "uuids", list)
        tags_list = _parse_json_field(tags, "tags", list)

        try:
            meta_form = json.loads(meta) or {}
        except JSONDecodeError as e:
            raise RequestValidationError(
                original_error=("The meta field must be a valid JSON-stringified dict or None. " f"Error: {str(e)}")
            )
        if not isinstance(meta_form, dict):
            raise RequestValidationError(
                original_error=(
                    "The meta field must be a valid JSON-stringified dict or None, " f"got {type(meta_form).__name__}."
                )
            )

        try:
            css_selectors_value = json.loads(css_selectors)
        except JSONDecodeError as e:
            raise RequestValidationError(
                original_error=(
                    "The css_selectors field must be a valid JSON-stringified list or None. " f"Error: {str(e)}"
                )
            )
        css_selectors_raw = css_selectors_value or []
        if not isinstance(css_selectors_raw, list):
            raise RequestValidationError(
                original_error=(
                    "The css_selectors field must be a JSON-stringified list of " "{action, selector} objects."
                )
            )
        try:
            css_selectors_list = [CssSelectorParams(**item).model_dump() for item in css_selectors_raw]
        except (ValidationError, TypeError) as e:
            raise RequestValidationError(original_error=f"Invalid css_selectors entry: {str(e)}")

        has_files = bool(files) and any(f.filename for f in files)
        has_urls = bool(urls_list)

        if has_files and has_urls:
            raise RequestValidationError(original_error="Provide either `files` or `urls`, not both.")
        if not has_files and not has_urls:
            raise RequestValidationError(original_error="At least one of `files` or `urls` is required.")

        source_count = len(urls_list) if has_urls else len(files)
        if len(uuids_list) != source_count:
            raise RequestValidationError(
                original_error="The number of UUIDs provided does not match the number of sources."
            )

        if css_selectors_list and has_files:
            raise RequestValidationError(original_error="css_selectors is only valid alongside `urls`.")

        preprocessor_params_dict = preprocessor_params.model_dump()

        if preprocessor_params_dict["remove_substrings"]:
            try:
                preprocessor_params_dict["remove_substrings"] = (
                    json.loads(preprocessor_params_dict["remove_substrings"]) or []
                )
            except JSONDecodeError as e:
                raise RequestValidationError(
                    original_error=(
                        "The remove_substrings field must be a valid JSON-stringified " f"list or None. Error: {str(e)}"
                    )
                )

        if preprocessor_params_dict.get("separators"):
            try:
                preprocessor_params_dict["separators"] = json.loads(preprocessor_params_dict["separators"]) or []
            except JSONDecodeError as e:
                raise RequestValidationError(
                    original_error=(
                        "The separators field must be a valid JSON-stringified list or None. " f"Error: {str(e)}"
                    )
                )

    except RequestValidationError as e:
        return JSONResponse(content=e.to_error_payload(), status_code=400)

    params = {
        "index": f"{institution_id}_{collection_name}",
        "preprocessor_params": preprocessor_params_dict,
    }
    structlog_contextvars = structlog_config.get_headers()

    if has_urls:
        params["tags"] = tags_list
        task_meta = index_urls.delay(
            urls_list,
            uuids_list,
            params,
            DOCUMENT_INDEXING_PIPELINE,
            css_selectors_list,
            structlog_contextvars=structlog_contextvars,
        )
    else:
        file_paths, file_metas = _persist_and_build_metas(files, uuids_list, tags_list, meta_form)
        task_meta = index_files.delay(
            file_paths,
            file_metas,
            params,
            INDEXING_PIPELINE,
            structlog_contextvars=structlog_contextvars,
        )

    return JSONResponse(content={"success": True, "task_id": task_meta.task_id})
