import json
from unittest.mock import MagicMock, mock_open, patch

import pytest
from fastapi import UploadFile
from fastapi.responses import JSONResponse

from haystack_api.controller.ingest import PreprocessorParams, ingest


@pytest.fixture
def mock_upload_file():
    file_mock = MagicMock(spec=UploadFile)
    file_mock.filename = "test_file.txt"
    file_mock.file = MagicMock()
    file_mock.file.read.side_effect = [b"test content", b""]
    return file_mock


@pytest.fixture
def valid_preprocessor_params():
    return PreprocessorParams(
        remove_substrings="[]",
        split_by="word",
        split_length=100,
        split_overlap=10,
        split_respect_sentence_boundary=True,
    )


@pytest.fixture
def empty_preprocessor_params():
    return PreprocessorParams()


# ---------- file-input happy path ----------


@patch("haystack_api.controller.ingest.index_files")
@patch("haystack_api.controller.ingest.uuid.uuid4")
@patch("haystack_api.controller.ingest.Path")
@patch("builtins.open", new_callable=mock_open)
@patch("haystack_api.controller.ingest.shutil.copyfileobj")
async def test_ingest_file_success(
    mock_copyfileobj,
    mock_file_open,
    mock_path,
    mock_uuid,
    mock_index_files,
    mock_upload_file,
    valid_preprocessor_params,
):
    mock_uuid.return_value.hex = "test_uuid"
    mock_path_instance = MagicMock()
    mock_path.return_value.__truediv__.return_value = mock_path_instance
    mock_path_instance.open.return_value.__enter__.return_value = mock_file_open

    mock_task = MagicMock()
    mock_task.task_id = "test_task_id"
    mock_index_files.delay.return_value = mock_task

    response = await ingest(
        files=[mock_upload_file],
        urls="[]",
        uuids=json.dumps(["file_uuid"]),
        tags=json.dumps(["tag1", "tag2"]),
        meta=json.dumps({"key": "value"}),
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 200
    assert json.loads(response.body) == {"success": True, "task_id": "test_task_id"}

    mock_index_files.delay.assert_called_once()
    args, _ = mock_index_files.delay.call_args
    assert len(args[0]) == 1
    assert args[1][0]["tags"] == ["tag1", "tag2"]
    assert args[1][0]["source"] == "test_file.txt"
    assert args[1][0]["uuid"] == "file_uuid"
    assert args[1][0]["key"] == "value"
    assert args[2]["index"] == "inst_coll"
    assert "preprocessor_params" in args[2]


@patch("haystack_api.controller.ingest.index_files")
@patch("haystack_api.controller.ingest.uuid.uuid4")
@patch("haystack_api.controller.ingest.Path")
@patch("builtins.open", new_callable=mock_open)
@patch("haystack_api.controller.ingest.shutil.copyfileobj")
async def test_ingest_multiple_files(
    mock_copyfileobj,
    mock_file_open,
    mock_path,
    mock_uuid,
    mock_index_files,
    valid_preprocessor_params,
):
    mock_uuid.return_value.hex = "test_uuid"
    mock_path_instance1 = MagicMock()
    mock_path_instance2 = MagicMock()
    mock_path.return_value.__truediv__.side_effect = [mock_path_instance1, mock_path_instance2]

    mock_task = MagicMock()
    mock_task.task_id = "test_task_id"
    mock_index_files.delay.return_value = mock_task

    file1 = MagicMock(spec=UploadFile)
    file1.filename = "f1.txt"
    file1.file = MagicMock()
    file2 = MagicMock(spec=UploadFile)
    file2.filename = "f2.txt"
    file2.file = MagicMock()

    response = await ingest(
        files=[file1, file2],
        urls="[]",
        uuids=json.dumps(["u1", "u2"]),
        tags="[]",
        meta="{}",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )

    assert response.status_code == 200
    args, _ = mock_index_files.delay.call_args
    assert len(args[0]) == 2
    assert args[1][0]["source"] == "f1.txt"
    assert args[1][1]["source"] == "f2.txt"
    assert args[1][0]["uuid"] == "u1"
    assert args[1][1]["uuid"] == "u2"


@patch("haystack_api.controller.ingest.index_files")
@patch("haystack_api.controller.ingest.uuid.uuid4")
@patch("haystack_api.controller.ingest.Path")
@patch("builtins.open", new_callable=mock_open)
@patch("haystack_api.controller.ingest.shutil.copyfileobj")
async def test_ingest_file_with_remove_substrings(
    mock_copyfileobj, mock_file_open, mock_path, mock_uuid, mock_index_files, mock_upload_file
):
    mock_uuid.return_value.hex = "test_uuid"
    mock_path_instance = MagicMock()
    mock_path.return_value.__truediv__.return_value = mock_path_instance
    mock_path_instance.open.return_value.__enter__.return_value = mock_file_open

    mock_task = MagicMock()
    mock_task.task_id = "test_task_id"
    mock_index_files.delay.return_value = mock_task

    preprocessor_params = PreprocessorParams(
        remove_substrings=json.dumps(["remove1", "remove2"]),
        separators=json.dumps(["\n\n", "\n"]),
    )

    response = await ingest(
        files=[mock_upload_file],
        urls="[]",
        uuids=json.dumps(["file_uuid"]),
        tags="[]",
        meta="{}",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=preprocessor_params,
    )

    assert response.status_code == 200
    args, _ = mock_index_files.delay.call_args
    assert args[2]["preprocessor_params"]["remove_substrings"] == ["remove1", "remove2"]
    assert args[2]["preprocessor_params"]["separators"] == ["\n\n", "\n"]


@patch("haystack_api.controller.ingest.index_files")
@patch("haystack_api.controller.ingest.uuid.uuid4")
@patch("haystack_api.controller.ingest.Path")
@patch("builtins.open", new_callable=mock_open)
@patch("haystack_api.controller.ingest.shutil.copyfileobj")
@patch("haystack_api.controller.ingest.structlog_config.get_headers")
async def test_ingest_passes_structlog_headers(
    mock_get_headers,
    mock_copyfileobj,
    mock_file_open,
    mock_path,
    mock_uuid,
    mock_index_files,
    mock_upload_file,
    valid_preprocessor_params,
):
    mock_uuid.return_value.hex = "test_uuid"
    mock_path_instance = MagicMock()
    mock_path.return_value.__truediv__.return_value = mock_path_instance
    mock_path_instance.open.return_value.__enter__.return_value = mock_file_open

    mock_task = MagicMock()
    mock_task.task_id = "test_task_id"
    mock_index_files.delay.return_value = mock_task
    mock_get_headers.return_value = {"request_id": "test-request-id"}

    response = await ingest(
        files=[mock_upload_file],
        urls="[]",
        uuids=json.dumps(["file_uuid"]),
        tags="[]",
        meta="{}",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 200
    mock_get_headers.assert_called_once()
    _, kwargs = mock_index_files.delay.call_args
    assert kwargs["structlog_contextvars"] == {"request_id": "test-request-id"}


# ---------- URL-input happy path ----------


@patch("haystack_api.controller.ingest.index_urls")
async def test_ingest_url_success(mock_index_urls, valid_preprocessor_params):
    mock_task = MagicMock()
    mock_task.task_id = "url_task_id"
    mock_index_urls.delay.return_value = mock_task

    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags=json.dumps(["scraped"]),
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 200
    assert json.loads(response.body) == {"success": True, "task_id": "url_task_id"}

    mock_index_urls.delay.assert_called_once()
    args, _ = mock_index_urls.delay.call_args
    assert args[0] == ["https://example.com"]
    assert args[1] == ["u1"]
    assert args[2]["index"] == "inst_coll"
    assert args[2]["tags"] == ["scraped"]
    assert args[4] == []  # css_selectors


@patch("haystack_api.controller.ingest.index_urls")
async def test_ingest_url_with_css_selectors(mock_index_urls, valid_preprocessor_params):
    mock_task = MagicMock()
    mock_task.task_id = "url_task_id"
    mock_index_urls.delay.return_value = mock_task

    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors=json.dumps([{"action": "remove", "selector": "footer"}]),
        preprocessor_params=valid_preprocessor_params,
    )

    assert response.status_code == 200
    args, _ = mock_index_urls.delay.call_args
    assert args[4] == [{"action": "remove", "selector": "footer"}]


# ---------- validation errors ----------


async def test_ingest_missing_institution(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "institution_id" in body["error"]["details"]["original_error_message"]


async def test_ingest_missing_collection(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_rejects_both_files_and_urls(mock_upload_file, valid_preprocessor_params):
    response = await ingest(
        files=[mock_upload_file],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["a", "b"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "either" in body["error"]["details"]["original_error_message"].lower()


async def test_ingest_rejects_empty_inputs(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls="[]",
        uuids="[]",
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "at least one" in body["error"]["details"]["original_error_message"].lower()


async def test_ingest_uuid_count_mismatch_urls(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://a.com", "https://b.com"]),
        uuids=json.dumps(["only-one"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "UUIDs" in body["error"]["details"]["original_error_message"]


async def test_ingest_uuid_count_mismatch_files(mock_upload_file, valid_preprocessor_params):
    response = await ingest(
        files=[mock_upload_file, mock_upload_file],
        urls="[]",
        uuids=json.dumps(["only-one"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_css_selectors_rejected_with_files(mock_upload_file, valid_preprocessor_params):
    response = await ingest(
        files=[mock_upload_file],
        urls="[]",
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors=json.dumps([{"action": "remove", "selector": "footer"}]),
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "css_selectors" in body["error"]["details"]["original_error_message"]


async def test_ingest_invalid_css_selector_entry(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors=json.dumps([{"action": "INVALID", "selector": "x"}]),
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_invalid_meta_json(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="not_json",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "meta" in body["error"]["details"]["original_error_message"]


async def test_ingest_meta_not_a_dict(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta=json.dumps(["not", "a", "dict"]),
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_invalid_tags_json(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="not_json",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_tags_not_a_list(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags=json.dumps({"not": "a list"}),
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_invalid_uuids_json(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids="not_json",
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_invalid_urls_json(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls="not_json",
        uuids="[]",
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_invalid_css_selectors_json(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="not_json",
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_css_selectors_not_a_list(valid_preprocessor_params):
    response = await ingest(
        files=[],
        urls=json.dumps(["https://example.com"]),
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors=json.dumps({"not": "a list"}),
        preprocessor_params=valid_preprocessor_params,
    )
    assert response.status_code == 400


async def test_ingest_invalid_remove_substrings(mock_upload_file):
    preprocessor_params = PreprocessorParams(remove_substrings="not_json")
    response = await ingest(
        files=[mock_upload_file],
        urls="[]",
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "remove_substrings" in body["error"]["details"]["original_error_message"]


async def test_ingest_invalid_separators(mock_upload_file):
    preprocessor_params = PreprocessorParams(separators="not_json")
    response = await ingest(
        files=[mock_upload_file],
        urls="[]",
        uuids=json.dumps(["u1"]),
        tags="[]",
        meta="null",
        institution_id="inst",
        collection_name="coll",
        css_selectors="null",
        preprocessor_params=preprocessor_params,
    )
    assert response.status_code == 400
    body = json.loads(response.body)
    assert "separators" in body["error"]["details"]["original_error_message"]
