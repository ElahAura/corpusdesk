"""Flask web interface for CorpusDesk."""

# AI-assisted application factory, request handling,
# upload validation and CSRF protection.

import os
import secrets

from importlib.util import find_spec
from pathlib import Path
from corpusdesk.concordance import search_concordance 
from corpusdesk.lexical import lexical_statistics

from corpusdesk.patterns import search_patterns 

from corpusdesk.collocations import collocation_statistics

from corpusdesk.comparison import compare_corpora
from corpusdesk.exports import csv_download 

from corpusdesk.corpus import (
    update_corpus,
    delete_corpus,
    delete_document,
)

from corpusdesk.manual import (
    edit_manual_annotation,
    list_manual_annotations,
)

from corpusdesk.annotation import (
    annotate_document,
    get_annotation_provenance,
    list_annotated_tokens,
) 

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    init_db,
)

from corpusdesk.corpus import (
    create_corpus,
    list_corpora,
    get_corpus,
    import_document,
    list_documents,
    get_document,
    list_document_tokens,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_FILE_BYTES = 512 * 1024


def create_app(test_config=None):
    """Create and configure the CorpusDesk application."""

    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )

    app.config.from_mapping(
        DATABASE=DEFAULT_DB_PATH,
        SECRET_KEY=(
            os.environ.get("CORPUSDESK_SECRET_KEY")
            or secrets.token_hex(32)
        ),
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
        SESSION_COOKIE_SAMESITE="Lax",
    )

    if test_config is not None:
        app.config.update(test_config)

    init_db(app.config["DATABASE"])

    spacy_available = find_spec("spacy") is not None

    @app.context_processor
    def inject_template_values():

        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_hex(32)

        return {
            "csrf_token": session["csrf_token"],
            "spacy_available": spacy_available,
        }

    @app.before_request
    def validate_csrf():

        if request.method == "POST":

            expected = session.get("csrf_token", "")
            supplied = request.form.get("csrf_token", "")

            if not expected or not secrets.compare_digest(
                expected.encode("utf-8"),
                supplied.encode("utf-8"),
            ):
                abort(400, "Invalid form token. Reload the page.")

    @app.get("/")
    def index():

        corpora = list_corpora(app.config["DATABASE"])

        return render_template(
            "index.html",
            corpora=corpora,
        )

    @app.post("/corpora")
    def create_corpus_route():

        try:

            corpus_id = create_corpus(
                name=request.form.get("name", ""),
                description=request.form.get("description"),
                db_path=app.config["DATABASE"],
            )

        except ValueError as exc:

            flash(str(exc), "error")

            return redirect(url_for("index"), code=303)

        flash("Corpus created successfully.", "success")

        return redirect(
            url_for(
                "corpus_detail",
                corpus_id=corpus_id,
            ),
            code=303,
        )

    @app.get("/corpora/<int:corpus_id>")
    def corpus_detail(corpus_id):

        corpus = get_corpus(
            corpus_id,
            app.config["DATABASE"],
        )

        if corpus is None:
            abort(404)

        documents = list_documents(
            corpus_id,
            app.config["DATABASE"],
        )

        return render_template(
            "corpus.html",
            corpus=corpus,
            documents=documents,
        )

    @app.post("/corpora/<int:corpus_id>/documents")
    def upload_document(corpus_id):

        if get_corpus(
            corpus_id,
            app.config["DATABASE"],
        ) is None:
            abort(404)

        try:

            uploaded = request.files.get("file")

            if uploaded is None or not uploaded.filename:
                raise ValueError("Select a text file.")

            if not uploaded.filename.lower().endswith(".txt"):
                raise ValueError("Only .txt files are supported.")

            raw = uploaded.stream.read(MAX_FILE_BYTES + 1)

            if len(raw) > MAX_FILE_BYTES:
                raise ValueError(
                    "Text files must not exceed 512 KiB."
                )

            try:
                content = raw.decode("utf-8-sig")

            except UnicodeDecodeError as exc:
                raise ValueError(
                    "The file must use UTF-8 encoding."
                ) from exc

            engine = request.form.get("engine", "custom")

            if engine not in {"custom", "spacy"}:
                raise ValueError("Unsupported processing engine.")

            if engine == "spacy" and not spacy_available:
                raise ValueError("spaCy is not installed.")

            document_id = import_document(
                corpus_id=corpus_id,
                title=request.form.get("title", ""),
                content=content,
                author=request.form.get("author") or None,
                genre=request.form.get("genre") or None,
                source=request.form.get("source") or None,
                engine=engine,
                db_path=app.config["DATABASE"],
            )

        except ValueError as exc:

            flash(str(exc), "error")

            return redirect(
                url_for(
                    "corpus_detail",
                    corpus_id=corpus_id,
                ),
                code=303,
            )

        flash("Document imported successfully.", "success")

        return redirect(
            url_for(
                "document_detail",
                document_id=document_id,
            ),
            code=303,
        )

    @app.get("/documents/<int:document_id>")
    def document_detail(document_id):

        document = get_document(
            document_id,
            app.config["DATABASE"],
        )

        if document is None:
            abort(404)

        tokens = list_document_tokens(
            document_id,
            limit=100,
            db_path=app.config["DATABASE"],
        )

        return render_template(
            "document.html",
            document=document,
            tokens=tokens,
        )
    @app.get("/corpora/<int:corpus_id>/concordance")
    def concordance(corpus_id):

        corpus = get_corpus(
            corpus_id,
            app.config["DATABASE"],
        )

        if corpus is None:
            abort(404)

        documents = list_documents(
            corpus_id,
            app.config["DATABASE"],
        )

        query = request.args.get("q", "")
        engine = request.args.get("engine", "custom")

        window = request.args.get("window", "5")
        document_filter = request.args.get("document_id", "")

        results = []
        error = None

        if query.strip():

            try:

                if engine not in {"custom", "spacy"}:
                    raise ValueError(
                        "Unsupported processing engine."
                    )

                if engine == "spacy" and not spacy_available:
                    raise ValueError("spaCy is not installed.")

                results = search_concordance(
                    corpus_id=corpus_id,
                    query=query,
                    window=int(window),
                    document_id=(
                        int(document_filter)
                        if document_filter
                        else None
                    ),
                    engine=engine,
                    db_path=app.config["DATABASE"],
                )

            except (ValueError, RuntimeError) as exc:

                error = str(exc)

        if request.args.get("download") == "csv" and not error:
            return csv_download(
                results,
                [
                    "document_id",
                    "title",
                    "position",
                    "match_start",
                    "match_end",
                    "left_context",
                    "keyword",
                    "right_context",
                ],
                f"concordance-corpus-{corpus_id}.csv",
            )

        return render_template(
            "concordance.html",
            corpus=corpus,
            documents=documents,
            query=query,
            engine=engine,
            window=window,
            document_filter=document_filter,
            results=results,
            error=error,
        )
    @app.get("/corpora/<int:corpus_id>/frequencies")
    def frequencies(corpus_id):

        corpus = get_corpus(
            corpus_id,
            app.config["DATABASE"],
        )

        if corpus is None:
            abort(404)

        documents = list_documents(
            corpus_id,
            app.config["DATABASE"],
        )

        engine = request.args.get("engine", "custom")
        document_filter = request.args.get("document_id", "")
        limit = request.args.get("limit", "100")

        statistics = None
        error = None

        try:

            if engine not in {"custom", "spacy"}:
                raise ValueError("Unsupported processing engine.")

            if engine == "spacy" and not spacy_available:
                raise ValueError("spaCy is not installed.")

            statistics = lexical_statistics(
                corpus_id=corpus_id,
                engine=engine,
                document_id=(
                    int(document_filter)
                    if document_filter
                    else None
                ),
                limit=int(limit),
                db_path=app.config["DATABASE"],
            )

        except (ValueError, RuntimeError) as exc:

            error = str(exc)

        if request.args.get("download") == "csv" and not error and statistics is not None:
            return csv_download(
                statistics["frequencies"],
                [
                    "rank",
                    "word",
                    "frequency",
                    "relative_frequency",
                    "per_million",
                    "document_frequency",
                ],
                f"frequencies-corpus-{corpus_id}.csv",
            )

        return render_template(
            "frequencies.html",
            corpus=corpus,
            documents=documents,
            statistics=statistics,
            engine=engine,
            document_filter=document_filter,
            limit=limit,
            error=error,
        )
    @app.get("/documents/<int:document_id>/annotations")
    def annotations(document_id):

        document = get_document(
            document_id,
            app.config["DATABASE"],
        )

        if document is None:
            abort(404)

        provenance = get_annotation_provenance(
            document_id,
            app.config["DATABASE"],
        )

        tokens = list_annotated_tokens(
            document_id,
            db_path=app.config["DATABASE"],
        )

        return render_template(
            "annotations.html",
            document=document,
            provenance=provenance,
            tokens=tokens,
        )

    @app.post("/documents/<int:document_id>/annotations")
    def run_annotations(document_id):

        if get_document(
            document_id,
            app.config["DATABASE"],
        ) is None:
            abort(404)

        try:

            count = annotate_document(
                document_id,
                app.config["DATABASE"],
            )

            flash(
                f"Successfully annotated {count} tokens.",
                "success",
            )

        except (ValueError, RuntimeError) as exc:

            flash(str(exc), "error")

        return redirect(
            url_for(
                "annotations",
                document_id=document_id,
            ),
            code=303,
        ) 
    @app.get("/corpora/<int:corpus_id>/patterns")
    def patterns(corpus_id):

        corpus = get_corpus(
            corpus_id,
            app.config["DATABASE"],
        )

        if corpus is None:
            abort(404)

        documents = list_documents(
            corpus_id,
            app.config["DATABASE"],
        )

        documents = [
            document
            for document in documents
            if document["engine"] == "spacy"
        ]

        pattern = request.args.get("pattern", "")
        window = request.args.get("window", "5")
        document_filter = request.args.get("document_id", "")

        results = []
        error = None

        if pattern.strip():

            try:

                results = search_patterns(
                    corpus_id=corpus_id,
                    pattern=pattern,
                    window=int(window),
                    document_id=(
                        int(document_filter)
                        if document_filter
                        else None
                    ),
                    db_path=app.config["DATABASE"],
                )

            except ValueError as exc:

                error = str(exc)

        if request.args.get("download") == "csv" and not error:
            return csv_download(
                results,
                [
                    "document_id",
                    "title",
                    "position",
                    "left_context",
                    "keyword",
                    "right_context",
                    "pos_sequence",
                    "model_name",
                    "model_version",
                ],
                f"patterns-corpus-{corpus_id}.csv",
            )

        return render_template(
            "patterns.html",
            corpus=corpus,
            documents=documents,
            pattern=pattern,
            window=window,
            document_filter=document_filter,
            results=results,
            error=error,
        )
    @app.get("/corpora/<int:corpus_id>/collocations")
    def collocations(corpus_id):

        corpus = get_corpus(
            corpus_id,
            app.config["DATABASE"],
        )

        if corpus is None:
            abort(404)

        documents = list_documents(
            corpus_id,
            app.config["DATABASE"],
        )

        engine = request.args.get("engine", "custom")
        document_filter = request.args.get("document_id", "")
        focus = request.args.get("focus", "")
        min_count = request.args.get("min_count", "2")
        ranking = request.args.get("ranking", "pmi")
        limit = request.args.get("limit", "100")

        statistics = None
        error = None

        try:

            if engine not in {"custom", "spacy"}:
                raise ValueError("Unsupported processing engine.")

            if engine == "spacy" and not spacy_available:
                raise ValueError("spaCy is not installed.")

            selected_document = (
                int(document_filter)
                if document_filter
                else None
            )

            if selected_document is not None:

                selected = next(
                    (
                        d for d in documents
                        if d["document_id"] == selected_document
                    ),
                    None,
                )

                if selected is None or selected["engine"] != engine:
                    raise ValueError(
                        "Select a document processed with "
                        "the chosen engine."
                    )

            statistics = collocation_statistics(
                corpus_id=corpus_id,
                engine=engine,
                document_id=selected_document,
                focus=focus,
                min_count=int(min_count),
                ranking=ranking,
                limit=int(limit),
                db_path=app.config["DATABASE"],
            )

        except (ValueError, RuntimeError) as exc:

            error = str(exc)

        if request.args.get("download") == "csv" and not error and statistics is not None:
            return csv_download(
                statistics["collocations"],
                [
                    "left_word",
                    "right_word",
                    "frequency",
                    "left_count",
                    "right_count",
                    "expected_count",
                    "per_million",
                    "pmi",
                ],
                f"collocations-corpus-{corpus_id}.csv",
            )

        return render_template(
            "collocations.html",
            corpus=corpus,
            documents=documents,
            statistics=statistics,
            engine=engine,
            document_filter=document_filter,
            focus=focus,
            min_count=min_count,
            ranking=ranking,
            limit=limit,
            error=error,
        )
    @app.get("/corpora/<int:corpus_id>/comparison")
    def comparison(corpus_id):

        corpus = get_corpus(
            corpus_id,
            app.config["DATABASE"],
        )

        if corpus is None:
            abort(404)

        alternatives = [
            item
            for item in list_corpora(app.config["DATABASE"])
            if item["corpus_id"] != corpus_id
        ]

        other_id = request.args.get("other_id", "")
        engine = request.args.get("engine", "custom")
        limit = request.args.get("limit", "100")

        other = None
        statistics = None
        error = None

        if other_id:

            try:

                if engine not in {"custom", "spacy"}:
                    raise ValueError(
                        "Unsupported processing engine."
                    )

                if engine == "spacy" and not spacy_available:
                    raise ValueError("spaCy is not installed.")

                selected_id = int(other_id)

                other = get_corpus(
                    selected_id,
                    app.config["DATABASE"],
                )

                if other is None:
                    raise ValueError(
                        "Comparison corpus does not exist."
                    )

                statistics = compare_corpora(
                    corpus_a=corpus_id,
                    corpus_b=selected_id,
                    engine=engine,
                    limit=int(limit),
                    db_path=app.config["DATABASE"],
                )

            except (ValueError, RuntimeError) as exc:

                error = str(exc)

        if request.args.get("download") == "csv" and not error and statistics is not None:
            return csv_download(
                statistics["words"],
                [
                    "word",
                    "count_a",
                    "count_b",
                    "rate_a",
                    "rate_b",
                    "difference",
                ],
                f"comparison-corpus-{corpus_id}.csv",
            )

        return render_template(
            "comparison.html",
            corpus=corpus,
            alternatives=alternatives,
            other=other,
            other_id=other_id,
            engine=engine,
            limit=limit,
            statistics=statistics,
            error=error,
        )
    @app.route(
        "/corpora/<int:corpus_id>/manage",
        methods=["GET", "POST"],
    )
    def manage_corpus(corpus_id):

        db = app.config["DATABASE"]

        corpus = get_corpus(corpus_id, db)

        if corpus is None:
            abort(404)

        documents = list_documents(corpus_id, db)

        if request.method == "POST":

            action = request.form.get("action")

            try:

                if action == "update":

                    update_corpus(
                        corpus_id,
                        name=request.form.get("name", ""),
                        description=request.form.get(
                            "description", ""
                        ),
                        db_path=db,
                    )

                    flash("Corpus updated.", "success")

                elif action == "delete_document":

                    if request.form.get("confirm") != "yes":
                        raise ValueError(
                            "Confirm deletion first."
                        )

                    document_id = int(
                        request.form.get("document_id", "")
                    )

                    if not any(
                        d["document_id"] == document_id
                        for d in documents
                    ):
                        abort(404)

                    delete_document(
                        document_id,
                        db_path=db,
                    )

                    flash("Document deleted.", "success")

                elif action == "delete_corpus":

                    if request.form.get("confirm") != "yes":
                        raise ValueError(
                            "Confirm deletion first."
                        )

                    delete_corpus(
                        corpus_id,
                        db_path=db,
                    )

                    flash("Corpus deleted.", "success")

                    return redirect(
                        url_for("index"),
                        code=303,
                    )

                else:

                    raise ValueError(
                        "Unsupported management action."
                    )

            except ValueError as exc:

                flash(str(exc), "error")

            return redirect(
                url_for(
                    "manage_corpus",
                    corpus_id=corpus_id,
                ),
                code=303,
            )

        return render_template(
            "manage.html",
            corpus=corpus,
            documents=documents,
        )


    @app.route(
        "/documents/<int:document_id>/manual",
        methods=["GET", "POST"],
    )
    def manual_annotations(document_id):

        db = app.config["DATABASE"]

        document = get_document(document_id, db)

        if document is None:
            abort(404)

        if request.method == "POST":

            try:

                action = request.form.get("action", "save")

                edit_manual_annotation(
                    document_id=document_id,
                    position=int(
                        request.form.get("position", "")
                    ),
                    category=request.form.get(
                        "category", ""
                    ),
                    label=request.form.get("label", ""),
                    note=request.form.get("note", ""),
                    action=action,
                    db_path=db,
                )

                flash(
                    "Annotation removed."
                    if action == "delete"
                    else "Annotation saved.",
                    "success",
                )

            except ValueError as exc:

                flash(str(exc), "error")

            return redirect(
                url_for(
                    "manual_annotations",
                    document_id=document_id,
                ),
                code=303,
            )

        return render_template(
            "manual.html",
            document=document,
            annotations=list_manual_annotations(
                document_id,
                db_path=db,
            ),
        )

    return app