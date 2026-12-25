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
    import_document,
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


def test_annotations_page(client, app, corpus_id):

    document_id = import_document(
        corpus_id,
        "Annotation Text",
        "Language matters.",
        db_path=app.config["DATABASE"],
    )

    response = client.get(
        f"/documents/{document_id}/annotations"
    )

    assert response.status_code == 200
    assert b"Linguistic Annotations" in response.data


def test_automatic_annotation_route(
    client,
    app,
    corpus_id,
    csrf,
):

    pytest.importorskip("spacy")
    pytest.importorskip("en_core_web_sm")

    document_id = import_document(
        corpus_id,
        "Annotation Text",
        "Researchers investigated language.",
        engine="spacy",
        db_path=app.config["DATABASE"],
    )

    response = client.post(
        f"/documents/{document_id}/annotations",
        data={"csrf_token": csrf},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Successfully annotated 4 tokens" in response.data
    assert b"en_core_web_sm" in response.data


def test_annotation_missing_document(client):

    response = client.get(
        "/documents/999/annotations"
    )

    assert response.status_code == 404


def test_patterns_page(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/patterns"
    )

    assert response.status_code == 200
    assert b"Grammatical Pattern Explorer" in response.data


def test_pattern_search_route(client, app, corpus_id):

    pytest.importorskip("spacy")
    pytest.importorskip("en_core_web_sm")

    from corpusdesk.annotation import annotate_document

    document_id = import_document(
        corpus_id,
        "Pattern Test",
        "The human mind processes information.",
        engine="spacy",
        db_path=app.config["DATABASE"],
    )

    annotate_document(
        document_id,
        db_path=app.config["DATABASE"],
    )

    response = client.get(
        f"/corpora/{corpus_id}/patterns",
        query_string={"pattern": '"human"'},
    )

    assert response.status_code == 200
    assert b"Showing 1" in response.data
    assert b"Pattern Test" in response.data


def test_invalid_pattern_route(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/patterns",
        query_string={"pattern": "INVALID"},
    )

    assert response.status_code == 200
    assert b"Unsupported POS tag" in response.data


def test_patterns_missing_corpus(client):

    response = client.get(
        "/corpora/999/patterns"
    )

    assert response.status_code == 404


def test_collocations_page(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/collocations"
    )

    assert response.status_code == 200
    assert b"Collocation Explorer" in response.data


def test_collocation_results(client, app, corpus_id):

    import_document(
        corpus_id,
        "Collocation Text",
        "Human language. Human language.",
        db_path=app.config["DATABASE"],
    )

    response = client.get(
        f"/corpora/{corpus_id}/collocations",
        query_string={
            "focus": "language",
            "min_count": "2",
        },
    )

    assert response.status_code == 200
    assert b"human" in response.data
    assert b"language" in response.data
    assert b"0.0000" in response.data


def test_collocations_missing_corpus(client):

    response = client.get(
        "/corpora/999/collocations"
    )

    assert response.status_code == 404


def test_invalid_collocation_frequency(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/collocations",
        query_string={"min_count": "0"},
    )

    assert response.status_code == 200
    assert b"Minimum frequency must be positive" in response.data


def test_comparison_page(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/comparison"
    )

    assert response.status_code == 200
    assert b"Corpus Comparison" in response.data


def test_comparison_results(client, app, corpus_id):

    from corpusdesk.corpus import create_corpus, import_document

    db = app.config["DATABASE"]

    other_id = create_corpus(
        "Comparison Corpus",
        db_path=db,
    )

    import_document(
        corpus_id,
        "Text A",
        "language cognition",
        db_path=db,
    )

    import_document(
        other_id,
        "Text B",
        "language learning",
        db_path=db,
    )

    response = client.get(
        f"/corpora/{corpus_id}/comparison",
        query_string={"other_id": other_id},
    )

    assert response.status_code == 200
    assert b"33.33%" in response.data
    assert b"Comparison Corpus" in response.data


def test_comparison_same_corpus(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/comparison",
        query_string={"other_id": corpus_id},
    )

    assert response.status_code == 200
    assert b"Select two different corpora" in response.data


def test_comparison_missing_corpus(client):

    response = client.get(
        "/corpora/999/comparison"
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "endpoint,query,column",
    [
        (
            "concordance",
            {"q": "language"},
            "keyword",
        ),
        (
            "frequencies",
            {},
            "word",
        ),
        (
            "patterns",
            {"pattern": '"language"'},
            "keyword",
        ),
        (
            "collocations",
            {"min_count": 1},
            "left_word",
        ),
        (
            "comparison",
            {},
            "word",
        ),
    ],
)
def test_analysis_csv_export(
    client,
    app,
    corpus_id,
    endpoint,
    query,
    column,
):

    import csv
    from io import StringIO

    from corpusdesk.corpus import (
        create_corpus,
        import_document,
    )

    db = app.config["DATABASE"]
    query = dict(query)

    if endpoint == "patterns":

        pytest.importorskip("spacy")
        pytest.importorskip("en_core_web_sm")

        from corpusdesk.annotation import annotate_document

        document_id = import_document(
            corpus_id,
            "Export Text",
            "Human language matters.",
            engine="spacy",
            db_path=db,
        )

        annotate_document(document_id, db_path=db)

    else:

        import_document(
            corpus_id,
            "Export Text",
            "Human language matters.",
            db_path=db,
        )

    if endpoint == "comparison":

        other_id = create_corpus(
            "Export Comparison",
            db_path=db,
        )

        import_document(
            other_id,
            "Second Text",
            "Language shapes cognition.",
            db_path=db,
        )

        query["other_id"] = other_id

    query["download"] = "csv"

    response = client.get(
        f"/corpora/{corpus_id}/{endpoint}",
        query_string=query,
    )

    assert response.status_code == 200
    assert response.mimetype == "text/csv"

    assert "attachment" in (
        response.headers["Content-Disposition"]
    )

    rows = list(csv.DictReader(
        StringIO(response.get_data(as_text=True))
    ))

    assert rows
    assert column in rows[0]

    assert any(
        row[column].lower() == "language"
        for row in rows
    )


def test_analysis_navigation(client, corpus_id):

    from html.parser import HTMLParser

    class LinkInspector(HTMLParser):

        def __init__(self):
            super().__init__()
            self.inside_link = False
            self.tool_links = []

        def handle_starttag(self, tag, attrs):

            if tag == "a":

                assert not self.inside_link
                self.inside_link = True

                attributes = dict(attrs)

                if "tool-card" in (
                    attributes.get("class", "").split()
                ):
                    self.tool_links.append(
                        attributes.get("href")
                    )

        def handle_endtag(self, tag):

            if tag == "a":
                self.inside_link = False

    response = client.get(f"/corpora/{corpus_id}")

    assert response.status_code == 200

    inspector = LinkInspector()

    inspector.feed(
        response.get_data(as_text=True)
    )

    assert not inspector.inside_link

    expected = {
        f"/corpora/{corpus_id}/{endpoint}"
        for endpoint in (
            "concordance",
            "frequencies",
            "patterns",
            "collocations",
            "comparison",
        )
    }

    assert len(inspector.tool_links) == 5
    assert set(inspector.tool_links) == expected


@pytest.mark.parametrize(
    "endpoint,query,column",
    [
        (
            "concordance",
            {"q": "language"},
            "keyword",
        ),
        (
            "frequencies",
            {},
            "word",
        ),
        (
            "patterns",
            {"pattern": '"language"'},
            "keyword",
        ),
        (
            "collocations",
            {"min_count": 1},
            "left_word",
        ),
        (
            "comparison",
            {},
            "word",
        ),
    ],
)
def test_analysis_csv_export(
    client,
    app,
    corpus_id,
    endpoint,
    query,
    column,
):

    import csv
    from io import StringIO

    from corpusdesk.corpus import (
        create_corpus,
        import_document,
    )

    db = app.config["DATABASE"]
    query = dict(query)

    if endpoint == "patterns":

        pytest.importorskip("spacy")
        pytest.importorskip("en_core_web_sm")

        from corpusdesk.annotation import annotate_document

        document_id = import_document(
            corpus_id,
            "Export Text",
            "Human language matters.",
            engine="spacy",
            db_path=db,
        )

        annotate_document(document_id, db_path=db)

    else:

        import_document(
            corpus_id,
            "Export Text",
            "Human language matters.",
            db_path=db,
        )

    if endpoint == "comparison":

        other_id = create_corpus(
            "Export Comparison",
            db_path=db,
        )

        import_document(
            other_id,
            "Second Text",
            "Language shapes cognition.",
            db_path=db,
        )

        query["other_id"] = other_id

    query["download"] = "csv"

    response = client.get(
        f"/corpora/{corpus_id}/{endpoint}",
        query_string=query,
    )

    assert response.status_code == 200
    assert response.mimetype == "text/csv"

    assert "attachment" in (
        response.headers["Content-Disposition"]
    )

    rows = list(csv.DictReader(
        StringIO(response.get_data(as_text=True))
    ))

    assert rows
    assert column in rows[0]

    assert any(
        row[column].lower() == "language"
        for row in rows
    )


def test_analysis_navigation(client, corpus_id):

    from html.parser import HTMLParser

    class LinkInspector(HTMLParser):

        def __init__(self):
            super().__init__()
            self.inside_link = False
            self.tool_links = []

        def handle_starttag(self, tag, attrs):

            if tag == "a":

                assert not self.inside_link
                self.inside_link = True

                attributes = dict(attrs)

                if "tool-card" in (
                    attributes.get("class", "").split()
                ):
                    self.tool_links.append(
                        attributes.get("href")
                    )

        def handle_endtag(self, tag):

            if tag == "a":
                self.inside_link = False

    response = client.get(f"/corpora/{corpus_id}")

    assert response.status_code == 200

    inspector = LinkInspector()

    inspector.feed(
        response.get_data(as_text=True)
    )

    assert not inspector.inside_link

    expected = {
        f"/corpora/{corpus_id}/{endpoint}"
        for endpoint in (
            "concordance",
            "frequencies",
            "patterns",
            "collocations",
            "comparison",
        )
    }

    assert len(inspector.tool_links) == 5
    assert set(inspector.tool_links) == expected


def test_manage_corpus_page(client, corpus_id):

    response = client.get(
        f"/corpora/{corpus_id}/manage"
    )

    assert response.status_code == 200
    assert b"Corpus Management" in response.data


def test_manage_corpus_update(
    client, app, corpus_id, csrf
):

    from corpusdesk.corpus import get_corpus

    response = client.post(
        f"/corpora/{corpus_id}/manage",
        data={
            "csrf_token": csrf,
            "action": "update",
            "name": "Updated Research Corpus",
            "description": "Updated description",
        },
    )

    assert response.status_code == 303

    corpus = get_corpus(
        corpus_id,
        app.config["DATABASE"],
    )

    assert corpus["name"] == "Updated Research Corpus"


def test_manage_document_deletion(
    client, app, corpus_id, csrf
):

    from corpusdesk.corpus import get_document

    db = app.config["DATABASE"]

    document_id = import_document(
        corpus_id,
        "Temporary Text",
        "Human language.",
        db_path=db,
    )

    response = client.post(
        f"/corpora/{corpus_id}/manage",
        data={
            "csrf_token": csrf,
            "action": "delete_document",
            "document_id": document_id,
            "confirm": "yes",
        },
    )

    assert response.status_code == 303
    assert get_document(document_id, db) is None


def test_deletion_requires_confirmation(
    client, app, corpus_id, csrf
):

    from corpusdesk.corpus import get_corpus

    response = client.post(
        f"/corpora/{corpus_id}/manage",
        data={
            "csrf_token": csrf,
            "action": "delete_corpus",
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Confirm deletion first" in response.data

    assert get_corpus(
        corpus_id,
        app.config["DATABASE"],
    ) is not None


def test_manage_corpus_deletion(
    client, app, corpus_id, csrf
):

    from corpusdesk.corpus import get_corpus

    response = client.post(
        f"/corpora/{corpus_id}/manage",
        data={
            "csrf_token": csrf,
            "action": "delete_corpus",
            "confirm": "yes",
        },
    )

    assert response.status_code == 303

    assert get_corpus(
        corpus_id,
        app.config["DATABASE"],
    ) is None


def test_manual_annotation_workflow(
    client, app, corpus_id, csrf
):

    document_id = import_document(
        corpus_id,
        "Manual Text",
        "Language matters.",
        db_path=app.config["DATABASE"],
    )

    response = client.post(
        f"/documents/{document_id}/manual",
        data={
            "csrf_token": csrf,
            "action": "save",
            "position": 1,
            "category": "semantics",
            "label": "Abstract concept",
            "note": "Example annotation",
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Abstract concept" in response.data
    assert b"Annotation saved" in response.data
