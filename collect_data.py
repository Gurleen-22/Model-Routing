"""Replay the original sample and checkpoint new Gemini responses."""

import json
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime

from providers import MODELS, PROTOCOL_VERSION, Gemini, GeminiError

SUBJECTS = (
    "high_school_mathematics",
    "college_mathematics",
    "high_school_physics",
    "college_physics",
    "high_school_chemistry",
    "high_school_computer_science",
)
DEFAULT_QUESTION_COUNT = 300
SPLIT_SEED = 42


def read_database(path):    #reading the original database
    if not path.is_file():
        raise ValueError(f"Checkpoint not found: {path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def original_sample(source_dir):
    with closing(read_database(source_dir / "responses.sqlite3")) as db:
        saved = db.execute("SELECT manifest FROM sample WHERE id = 1").fetchone()
        if saved is None:
            raise ValueError("The original checkpoint has no saved sample.")
        manifest = json.loads(saved[0])
        groq = db.execute(
            "SELECT question_id, result FROM responses WHERE provider = 'groq' ORDER BY question_id"
        ).fetchall()
    settings = manifest["settings"]
    if (settings["seed"] != SPLIT_SEED or settings["count"] != DEFAULT_QUESTION_COUNT
            or settings["subjects"] != list(SUBJECTS) or len(manifest["questions"]) != DEFAULT_QUESTION_COUNT
            or settings["models"]["groq"] != MODELS["groq"]
            or settings["models"].get("ollama") != "llama3.2:1b"
            or [index for index, _ in groq] != list(range(DEFAULT_QUESTION_COUNT))):
        raise ValueError("Use the original 300-question Ollama/Groq checkpoint with seed 42.")
    return manifest, groq


def prepare_checkpoint(db, source_dir):
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS sample (id INTEGER PRIMARY KEY, manifest TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS responses (
            question_id INTEGER, provider TEXT, result TEXT NOT NULL,
            PRIMARY KEY (question_id, provider))""")
        saved = db.execute("SELECT manifest FROM sample WHERE id = 1").fetchone()
        if saved:
            manifest = json.loads(saved[0])
            validate_manifest(manifest)
            if manifest["source_dir"] != str(source_dir.resolve()):
                raise ValueError("Use the original --source-run-dir for this checkpoint.")
        else:
            original, groq = original_sample(source_dir)
            manifest = {
                "settings": original["settings"] | {"models": MODELS, "protocol": PROTOCOL_VERSION},
                "questions": original["questions"],
                "source_dir": str(source_dir.resolve()),
                "split_seed": SPLIT_SEED,
            }
            db.execute("INSERT INTO sample VALUES (1, ?)", (json.dumps(manifest),))
            db.executemany("INSERT INTO responses VALUES (?, 'groq', ?)", groq)
        db.execute("""CREATE TABLE IF NOT EXISTS gemini_attempts (
            id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL, started_at REAL NOT NULL,
            state TEXT NOT NULL, error TEXT, http_status INTEGER, retry_at REAL, latency_s REAL)""")
        db.execute("CREATE TABLE IF NOT EXISTS gemini_probe (id INTEGER PRIMARY KEY, result TEXT NOT NULL)")
    return manifest


def verify_access(args):
    with closing(open_checkpoint(args)) as db:
        prepare_checkpoint(db, args.source_run_dir)
        api = Gemini()
        result = api.answer("What is 1 + 1?", ["1", "2", "3", "4"], max_tokens=32)
        if result["answer"] is None:
            raise ValueError("Gemini accepted the request but returned no parseable answer. Collection remains locked.")
        with db:
            db.execute("INSERT OR REPLACE INTO gemini_probe VALUES (1, ?)", (json.dumps(result),))
        print(f"Verified {result['model']}: answer {result['answer']}, "
              f"{result['prompt_tokens']} input tokens, {result['completion_tokens']} output tokens, "
              f"estimated USD {result['estimated_usd']:.8f}.")


def validate_manifest(manifest):
    settings = manifest["settings"]
    if (settings["models"] != MODELS or settings["protocol"] != PROTOCOL_VERSION
            or manifest.get("split_seed") != SPLIT_SEED):
        raise ValueError("Choose a separate run directory for the Gemini experiment.")


def reserve_attempt(db, interval, retry_uncertain):
    with db:
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute("""SELECT question_id, state, started_at, retry_at FROM gemini_attempts
                               ORDER BY id DESC LIMIT 1""").fetchone()
        now = time.time()
        if latest:
            question_id, state, started_at, retry_at = latest
            if state in ("pending", "uncertain") and not retry_uncertain:
                raise RuntimeError(
                    f"Question {question_id + 1} has an uncertain request outcome. Verify that the previous "
                    "collector stopped and review Google AI Studio usage before using --retry-uncertain."
                )
            if retry_at is not None and retry_at > now:
                resume = datetime.fromtimestamp(retry_at, UTC).isoformat(timespec="seconds")
                raise RuntimeError(f"Gemini cooldown is active until {resume}.")
            delay = started_at + interval - now
            if delay > 0:
                return None, delay
        completed = {index for index, in db.execute("SELECT question_id FROM responses WHERE provider = 'gemini'")}
        index = next((i for i in range(DEFAULT_QUESTION_COUNT) if i not in completed), None)
        if index is None:
            return None, 0
        attempt = db.execute(
            "INSERT INTO gemini_attempts (question_id, started_at, state) VALUES (?, ?, 'pending')",
            (index, now),
        )
        return (index, attempt.lastrowid), 0


def open_checkpoint(args):
    if args.run_dir.resolve() == args.source_run_dir.resolve():
        raise ValueError("Use a separate --run-dir to preserve the original experiment.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(args.run_dir / "responses.sqlite3")


def collect(args):
    with closing(open_checkpoint(args)) as db:
        manifest = prepare_checkpoint(db, args.source_run_dir)
        completed = db.execute("SELECT COUNT(*) FROM responses WHERE provider = 'gemini'").fetchone()[0]
        if completed == DEFAULT_QUESTION_COUNT:
            print("Gemini collection is already complete.")
            return
        if db.execute("SELECT 1 FROM gemini_probe WHERE id = 1").fetchone() is None:
            raise ValueError("Run check-model once for this run directory before collecting Gemini responses.")
        api = Gemini()
        remaining = float("inf") if args.max_requests is None else args.max_requests
        retry_uncertain = args.retry_uncertain
        temporary_failures = 0
        while remaining > 0:
            attempt, delay = reserve_attempt(db, args.interval, retry_uncertain)
            if delay:
                time.sleep(delay)
                continue
            if attempt is None:
                break
            index, attempt_id = attempt
            retry_uncertain = False
            row = manifest["questions"][index]
            remaining -= 1
            try:
                result = api.answer(row["question"], row["choices"])
            except GeminiError as error:
                if error.transient:
                    temporary_failures += 1
                    backoff = 2 ** temporary_failures
                    error.retry_at = time.time() + backoff
                with db:
                    db.execute("""UPDATE gemini_attempts SET state = ?, error = ?, http_status = ?,
                                  retry_at = ?, latency_s = ? WHERE id = ?""",
                               ("uncertain" if error.uncertain else "rejected", str(error), error.status,
                                error.retry_at, error.latency_s, attempt_id))
                if error.transient and temporary_failures <= 2 and remaining > 0:
                    print(f"{error} Retrying after {backoff} seconds.", flush=True)
                    time.sleep(backoff)
                    continue
                raise
            temporary_failures = 0
            result["correct"] = result["answer"] == row["gold"]
            with db:
                db.execute("INSERT INTO responses VALUES (?, 'gemini', ?)", (index, json.dumps(result)))
                db.execute("UPDATE gemini_attempts SET state = 'complete', latency_s = ? WHERE id = ?",
                           (result["latency_s"], attempt_id))
            completed += 1
            print(f"{completed}/{DEFAULT_QUESTION_COUNT} Gemini: {result['answer'] or 'unparsed'}", flush=True)
            if completed == DEFAULT_QUESTION_COUNT:
                break
    print(f"Gemini responses saved in {args.run_dir}. Run the same command to resume if needed.")


def load_collection(run_dir):
    with closing(read_database(run_dir / "responses.sqlite3")) as db:
        saved = db.execute("SELECT manifest FROM sample WHERE id = 1").fetchone()
        if saved is None:
            raise ValueError("Run collect before training.")
        manifest = json.loads(saved[0])
        validate_manifest(manifest)
        questions = manifest["questions"]
        for index, provider, result in db.execute("SELECT * FROM responses"):
            questions[index][provider] = json.loads(result)
    if any(provider not in row for row in questions for provider in MODELS):
        raise ValueError("Resume collect before training. All 300 questions need both responses.")
    return questions
