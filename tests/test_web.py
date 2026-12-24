"""Integration tests for the CorpusDesk web interface."""

# AI-assisted web integration and upload validation tests.

from io import BytesIO

import pytest

from corpusdesk.web import create_app, MAX_FILE_BYTES

from corpusdesk.corpus import (
    create_corpus,
    list_corpora,
    list_documents,
    get_document,
)


@pytest.fixture
def app(tmp_path):

    return create_app({
        "TESTING": True,
        "DATABASE": tmp_path / "test.db",
        "SECRET_KEY": "test-only-key",
    })


@pytest.fixture
def client(app):

    client = app.test_client()

    client.get("/")

    return client


@pytest.fixture
def csrf(client):

    with client.session_transaction() as session:
        return session["csrf_token"]


@pytest.fixture
def corpus_id(app):

    return create_corpus(
        "Test Corpus",
        db_path=app.config["DATABASE"],
    )


def test_home(client):

    response = client.get("/")

    assert response.status_code == 200
    assert b"My Corpora" in response.data
    assert b"csrf_token" in response.data


def test_create_corpus(client, app, csrf):

    response = client.post(
        "/corpora",
        data={
            "name": "Academic English",
            "description": "Research documents",
            "csrf_token": csrf,
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Academic English" in response.data
    assert len(list_corpora(app.config["DATABASE"])) == 1


def test_empty_corpus_name(client, app, csrf):

    response = client.post(
        "/corpora",
        data={
            "name": "",
            "csrf_token": csrf,
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert list_corpora(app.config["DATABASE"]) == []


def test_upload_document(client, app, corpus_id, csrf):

    text = "Café matters.\r\n"

    response = client.post(
        f"/corpora/{corpus_id}/documents",
        data={
            "title": "Example Document",
            "engine": "custom",
            "csrf_token": csrf,
            "file": (
                BytesIO(text.encode("utf-8")),
                "example.txt",
            ),
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Token inspector" in response.data

    documents = list_documents(
        corpus_id,
        app.config["DATABASE"],
    )

    assert len(documents) == 1
    assert documents[0]["token_count"] == 3

    document = get_document(
        documents[0]["document_id"],
        app.config["DATABASE"],
    )

    assert document["content"] == text


@pytest.mark.parametrize(
    "filename, content",
    [
        ("invalid.txt", b"\xff"),
        ("invalid.csv", b"Language"),
        ("oversized.txt", b"a" * (MAX_FILE_BYTES + 1)),
        ("empty.txt", b""),
    ],
)
def test_invalid_upload(
    client,
    app,
    corpus_id,
    csrf,
    filename,
    content,
):

    response = client.post(
        f"/corpora/{corpus_id}/documents",
        data={
            "title": "Invalid Document",
            "csrf_token": csrf,
            "file": (BytesIO(content), filename),
        },
        follow_redirects=True,
    )

    assert response.status_code == 200

    assert list_documents(
        corpus_id,
        app.config["DATABASE"],
    ) == []


def test_csrf_protection(client, app):

    response = client.post(
        "/corpora",
        data={"name": "Invalid Request"},
    )

    assert response.status_code == 400

    assert list_corpora(app.config["DATABASE"]) == []


@pytest.mark.parametrize(
    "path",
    [
        "/corpora/999",
        "/documents/999",
    ],
)
def test_missing_pages(client, path):

    assert client.get(path).status_code == 404


def test_invalid_engine(
    client,
    app,
    corpus_id,
    csrf,
):

    response = client.post(
        f"/corpora/{corpus_id}/documents",
        data={
            "title": "Invalid Engine",
            "engine": "unknown",
            "csrf_token": csrf,
            "file": (
                BytesIO(b"Language matters."),
                "example.txt",
            ),
        },
        follow_redirects=True,
    )

    assert response.status_code == 200

    assert list_documents(
        corpus_id,
        app.config["DATABASE"],
    ) == []


def test_concordance_page(client, corpus_id):
    response = client.get(
        f"/corpora/{corpus_id}/concordance"
    )

    assert response.status_code == 200
    assert b"Concordance Explorer" in response.data


def test_concordance_search(client, app, corpus_id):
    from corpusdesk.corpus import import_document

    import_document(
        corpus_id,
        "Research Text",
        "Human language matters.",
        db_path=app.config["DATABASE"],
    )

    response = client.get(
        f"/corpora/{corpus_id}/concordance",
        query_string={"q": "language"},
    )

    assert response.status_code == 200
    assert b"Showing 1" in response.data
    assert b"Research Text" in response.data


def test_concordance_missing_corpus(client):
    response = client.get(
        "/corpora/999/concordance"
    )

    assert response.status_code == 404


def test_frequencies_page(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/frequencies"
    )

    assert response.status_code == 200
    assert b"Lexical Statistics" in response.data


def test_frequencies_results(client, app, corpus_id):

    from corpusdesk.corpus import import_document

    import_document(
        corpus_id,
        "Frequency Text",
        "Language language matters.",
        db_path=app.config["DATABASE"],
    )

    response = client.get(
        f"/corpora/{corpus_id}/frequencies"
    )

    assert response.status_code == 200
    assert b"Type-token ratio" in response.data
    assert b"language" in response.data
    assert b"66.67%" in response.data


def test_frequencies_missing_corpus(client):

    response = client.get(
        "/corpora/999/frequencies"
    )

    assert response.status_code == 404
