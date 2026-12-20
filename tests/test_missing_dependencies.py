"""A missing optional package raises one `missing_dependency` error that says what to install. A package that is
installed but fails to import one of its own dependencies keeps its original error."""
import functools
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.media import blobs
from laceleaf.search import embedders
from laceleaf.sources import remote
from laceleaf_tools.files import html
from laceleaf_tools.media import audio, video
from laceleaf_tools.vectors import ann, e5, similarity

ocr = importlib.import_module("laceleaf_tools.pdfs.ocr")

extract = importlib.import_module("laceleaf_tools.extraction.extract")   # the package exports a function of the same name


def _df(b):
    return b["t"].df()


def _fetchdf(b):
    return b["t"].fetchdf()


def _pl(b):
    return b["t"].pl()


def _av(b):
    with blobs.open_av_stream(__file__):
        pass


def _video_frames(b):
    return next(video.video_frames.fn(None))


def _s3(b):
    return remote.S3Remote("some-bucket", "desk", None)


def _extract(b):
    return extract._litellm_extract("system", "user", model="openai/gpt-4.1-mini")


def _embed(b):
    return embedders._litellm_encode(["text"], model="openai/text-embedding-3-small")


def _label(b):
    return similarity._litellm_label([], model="openai/gpt-4.1-mini", input_mode="text")


def _template(b):
    return extract.Template("{{ text }}")


def _e5_hub(b):
    return e5._hub()


def _e5_session(b, monkeypatch):
    monkeypatch.setattr(e5, "_session", functools.cache(e5._session.__wrapped__))
    return e5._session()


def _rapidocr(b, monkeypatch):
    monkeypatch.setattr(ocr, "_rapidocr_engine", functools.cache(ocr._rapidocr_engine.__wrapped__))
    return ocr._get_rapidocr()


def _whisper(b, monkeypatch):
    monkeypatch.setattr(audio, "_whisper_model", functools.cache(audio._whisper_model.__wrapped__))
    return audio._get_whisper_model("base")


def _html(b):
    return html.parse_html("<p>hello</p>")


def _usearch(b):
    return ann._search_usearch([], [], None, None, None)


CASES = [
    ("pandas", _df, ".df() needs pandas. Install it with python -m pip install pandas, or use .rows() for Python dictionaries."),
    ("pandas", _fetchdf, ".fetchdf() needs pandas. Install it with python -m pip install pandas"),
    ("polars", _pl, ".pl() needs polars. Install it with python -m pip install polars"),
    ("av", _av, "laceleaf[media]"),
    ("av", _video_frames, "laceleaf[media]"),
    ("boto3", _s3, "laceleaf[s3]"),
    ("litellm", _extract, "laceleaf[llm]"),
    ("litellm", _embed, "laceleaf[llm]"),
    ("litellm", _label, "laceleaf[llm]"),
    ("jinja2", _template, "laceleaf[llm]"),
    ("huggingface_hub", _e5_hub, "laceleaf[e5]"),
    ("onnxruntime", _e5_session, "laceleaf[e5]"),
    ("tokenizers", _e5_session, "laceleaf[e5]"),
    ("rapidocr", _rapidocr, "laceleaf[ocr]"),
    ("onnxruntime", _rapidocr, "laceleaf[ocr]"),
    ("faster_whisper", _whisper, "laceleaf[audio]"),
    ("selectolax.lexbor", _html, "laceleaf[html]"),
    ("usearch.index", _usearch, "reinstall laceleaf"),
]
IDS = [f"{mod}-{fn.__name__.strip('_')}" for mod, fn, _ in CASES]


def _call(fn, b, monkeypatch):
    return fn(b, monkeypatch) if fn in (_e5_session, _rapidocr, _whisper) else fn(b)


@pytest.fixture
def table(b):
    b.add_table("t", pa.table({"id": [1, 2]}), key="id")
    return b


@pytest.mark.parametrize(("module", "fn", "hint"), CASES, ids=IDS)
def test_a_missing_package_names_what_to_install(table, monkeypatch, module, fn, hint):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(laceleaf.LaceleafError) as err:
        _call(fn, table, monkeypatch)
    assert err.value.code == "missing_dependency"
    assert hint in str(err.value)


@pytest.mark.parametrize(
    ("blocked_modules", "fn", "hint"),
    [
        (("laceleaf_tools._common._llm",), _embed, "laceleaf[llm]"),
        (("laceleaf_tools", "laceleaf_tools._common._llm"), _embed, "laceleaf[llm]"),
        (("laceleaf_tools.vectors.e5",), lambda _b: embedders._e5_small_encode(["text"]), "laceleaf[e5]"),
        (("laceleaf_tools", "laceleaf_tools.vectors.e5"), lambda _b: embedders._e5_small_encode(["text"]), "laceleaf[e5]"),
    ],
    ids=["llm-module", "llm-pkg", "e5-module", "e5-pkg"],
)
def test_missing_laceleaf_tools_for_embedders_names_extra(monkeypatch, blocked_modules, fn, hint):
    for mod in blocked_modules:
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(laceleaf.LaceleafError) as err:
        fn(None)
    assert err.value.code == "missing_dependency"
    assert hint in str(err.value)


def test_laceleaf_tools_imports_without_llm_extras_in_subprocess():
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    script = (
        "import sys\n"
        "for mod in ('jinja2', 'jinja2.meta', 'litellm'):\n"
        "    sys.modules[mod] = None\n"
        "import laceleaf\n"
        "import laceleaf_tools\n"
        "from laceleaf_tools import (\n"
        "    Template,\n"
        "    embed,\n"
        "    extract,\n"
        "    find_mentions,\n"
        "    html_text,\n"
        "    ocr_pages,\n"
        "    parse_html,\n"
        "    transcribe_audio,\n"
        "    video_frames,\n"
        ")\n"
        "assert callable(video_frames.fn)\n"
        "assert callable(embed)\n"
        "assert callable(transcribe_audio)\n"
        "assert callable(html_text.fn)\n"
        "assert callable(parse_html)\n"
        "assert callable(ocr_pages)\n"
        "assert callable(extract)\n"
        "assert callable(find_mentions)\n"
        "try:\n"
        "    Template('{{ text }}')\n"
        "except laceleaf.LaceleafError as exc:\n"
        "    assert exc.code == 'missing_dependency', exc\n"
        "    assert 'laceleaf[llm]' in str(exc), exc\n"
        "else:\n"
        "    raise AssertionError('Template unexpectedly succeeded without jinja2')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_adding_audio_without_pyav_says_to_install_it(b, monkeypatch, tmp_path):
    from conftest import make_wav

    monkeypatch.setitem(sys.modules, "av", None)
    make_wav(tmp_path / "x.wav", 2)
    notices = b.add_files("files", [str(tmp_path / "x.wav")], root=str(tmp_path)).summary.notices
    assert notices == ["x.wav: could not be read as audio without PyAV. Install it with python -m pip install av, then add the file again to refresh its media details."]


@pytest.mark.parametrize(("module", "fn", "hint"), CASES, ids=IDS)
def test_a_broken_install_keeps_its_own_error(table, monkeypatch, tmp_path, module, fn, hint):
    top = module.partition(".")[0]
    pkg = tmp_path / top
    pkg.mkdir()
    (pkg / "__init__.py").write_text("import laceleaf_test_absent_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [n for n in sys.modules if n == top or n.startswith(top + ".")]:
        monkeypatch.delitem(sys.modules, name)
    importlib.invalidate_caches()
    with pytest.raises(ModuleNotFoundError) as err:
        _call(fn, table, monkeypatch)
    assert err.value.name == "laceleaf_test_absent_dependency"


@pytest.mark.parametrize("method", ["df", "fetchdf", "to_df"])
def test_a_bad_query_keeps_duckdbs_error_without_pandas(b, monkeypatch, method):
    import duckdb

    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(duckdb.ConversionException):
        getattr(b.sql("SELECT 'bad'::INT"), method)()


@pytest.mark.parametrize("method", ["df", "fetchdf", "to_df"])
def test_a_query_error_quoting_the_pandas_message_keeps_its_own_error(b, monkeypatch, method):
    import duckdb

    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(duckdb.InvalidInputException, match="required by this dataset"):
        getattr(b.sql("SELECT error('column ''pandas'' is required by this dataset')"), method)()
