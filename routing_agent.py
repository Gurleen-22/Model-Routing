"""Train, evaluate, and run the question router."""

import ast
import json
import re
from collections import Counter
from random import Random
from time import perf_counter

from collect_data import SPLIT_SEED, SUBJECTS, load_collection
from providers import LETTERS, MODELS, Gemini, Groq, estimate_cost

BASELINES = {"gemini": "Always Gemini 3.5 Flash-Lite", "groq": "Always Groq"}
ROUTER = "ML Router"
DIFFICULTY_ROUTER = "Difficulty Router"

ONE_OPERATION = re.compile(r"(?:what is\s+|calculate\s+|evaluate\s+)?-?\d+(?:\.\d+)?\s*[+−×*/÷-]\s*-?\d+(?:\.\d+)?[?=.]?")
DIRECT_RECALL = re.compile(
    r"(?:what is the (?:capital|chemical symbol|atomic number|si unit|definition) (?:of|for) .+"
    r"|which (?:element|planet|gas|country|organ|unit) .+"
    r"|who (?:wrote|discovered|invented) .+)\?"
)
COMPLEX_LANGUAGE = re.compile(
    r"\b(?:if|assuming|given|except|least|false|why|explain|derive|prove|infer|following|respectively)\b"
)
MEDIUM_FORMAT = re.compile(
    r"(?:what is \d+(?:\.\d+)?\s*% of -?\d+(?:\.\d+)?"
    r"|(?:what is|calculate|find) the (?:mean|average|median) of "
    r"-?\d+(?:\.\d+)?(?:,\s*-?\d+(?:\.\d+)?){1,5}(?:,?\s+and\s+-?\d+(?:\.\d+)?)?"
    r"|convert -?\d+(?:\.\d+)? [a-z]+ to [a-z]+)[?.]?"
)


def is_medium_arithmetic(stem):
    expression = re.sub(r"^(?:what is|calculate|evaluate)\s+", "", stem).rstrip("?.=")
    expression = expression.translate(str.maketrans({"×": "*", "÷": "/", "−": "-"}))
    if len(expression) > 60 or not re.fullmatch(r"[0-9. ()+*/-]+", expression):
        return False
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return False
    nodes = list(ast.walk(tree))
    operations = sum(isinstance(node, ast.BinOp) for node in nodes)
    return 2 <= operations <= 3 and all(
        isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                          ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub))
        for node in nodes
    )


def difficulty_route(question, choices):
    stem = " ".join(question.casefold().split())
    if ONE_OPERATION.fullmatch(stem):
        return "gemini", "simple", "One arithmetic operation"
    concise_choices = all(len(choice.split()) <= 8 for choice in choices)
    if (len(stem.split()) <= 20 and concise_choices and DIRECT_RECALL.fullmatch(stem)
            and not COMPLEX_LANGUAGE.search(stem)):
        return "gemini", "simple", "Direct factual recall"
    if concise_choices and (MEDIUM_FORMAT.fullmatch(stem) or is_medium_arithmetic(stem)):
        return "gemini", "medium", "Recognized short calculation or conversion"
    return "groq", "complex_or_uncertain", "Outside the simple and medium rules"


def evaluate_difficulty(args):
    output_dir = args.output_dir or args.run_dir / "difficulty"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Choose an empty --output-dir to preserve the existing reports.")
    _, _, test = split_questions(load_collection(args.run_dir), SPLIT_SEED)
    for row in test:
        row["groq"]["estimated_usd"] = estimate_cost("groq", row["groq"])
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluate(output_dir, test, None, None, None, difficulty=True)

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


def split_questions(rows, seed):
    rng = Random(seed)
    training, validation, test = [], [], []
    for subject in SUBJECTS:
        group = [row for row in rows if row["subject"] == subject]
        if len(group) < 3:
            raise ValueError(f"Collect at least three questions for {subject} to split it three ways.")
        rng.shuffle(group)
        holdout_size = max(1, (len(group) + 2) // 5)
        training.extend(group[2 * holdout_size:])
        validation.extend(group[:holdout_size])
        test.extend(group[holdout_size:2 * holdout_size])
    return training, validation, test


def encode(encoder, rows):
    # Encode each field separately so a long stem cannot truncate the options.
    texts = [text for row in rows for text in (row["question"], *row["choices"])]
    vectors = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.reshape(len(rows), -1)


def preferred_provider(row, usd_per_second):
    def rank(provider):
        result = row[provider]
        cost = result["estimated_usd"]
        latency = result["latency_s"]
        if result["correct"]:
            return False, cost, latency
        return True, cost + usd_per_second * latency, latency

    return min(MODELS, key=rank)


def gemini_score(classifier, vectors):
    probabilities = classifier.predict_proba(vectors)
    classes = list(classifier.classes_)
    return float(probabilities[0, classes.index("gemini")]) if "gemini" in classes else 0.0


def threshold_provider(score, threshold):
    return "gemini" if score >= threshold else "groq"


def timed_vectors(encoder, rows):
    for row in rows:
        start = perf_counter()
        vectors = encode(encoder, [row])
        yield vectors, perf_counter() - start


def validation_metrics(rows, scores, labels, threshold, strength, class_weight=None):
    providers = [threshold_provider(score, threshold) for score, _ in scores]
    results = [row[provider] for row, provider in zip(rows, providers, strict=True)]
    n = len(rows)
    # The endpoint policies are fixed providers and require no router computation.
    overhead = sum(seconds for _, seconds in scores) if strength is not None else 0.0
    correct = sum(result["correct"] for result in results)
    confusion = Counter(zip(labels, providers, strict=True))
    return {
        "strategy": ROUTER if strength is not None else BASELINES[providers[0]],
        "class_weight": class_weight, "C": strength, "gemini_threshold": threshold,
        "accuracy": correct / n, "correct_count": correct,
        "mean_estimated_usd": sum(result["estimated_usd"] for result in results) / n,
        "mean_latency_s": (sum(result["latency_s"] for result in results) + overhead) / n,
        "gemini_count": providers.count("gemini"), "groq_count": providers.count("groq"),
        "gemini_pct": 100 * providers.count("gemini") / n,
        "groq_pct": 100 * providers.count("groq") / n,
        **{f"actual_{actual}_predicted_{predicted}": confusion[actual, predicted]
           for actual in MODELS for predicted in MODELS},
    }


def train(args):
    import joblib
    import pandas as pd
    from sentence_transformers import SentenceTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    output_dir = args.output_dir or args.run_dir
    artifacts = ("router.joblib", "held_out_predictions.csv", "metrics.csv", "subject_metrics.csv",
                 "routing_decisions.csv", "comparison.png", "validation_thresholds.csv", "label_counts.csv",
                 "parser_audit.csv", "validation_probabilities.csv", "accuracy_vs_groq_usage.png",
                 "validation_tradeoffs.png")
    if any((output_dir / name).exists() for name in artifacts):
        raise ValueError("Reports already exist. Choose a fresh --output-dir to preserve them.")
    rows = load_collection(args.run_dir)
    for row in rows:
        for provider in MODELS:
            result = row[provider]
            if provider == "groq":
                result["estimated_usd"] = estimate_cost(provider, result)

    training, validation, test = split_questions(rows, SPLIT_SEED)
    labels = [preferred_provider(row, args.usd_per_second) for row in training]
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformer(EMBEDDER)
    train_vectors = encode(encoder, training)
    validation_vectors = list(timed_vectors(encoder, validation))
    validation_labels = [preferred_provider(row, args.usd_per_second) for row in validation]
    candidates = []
    probability_records = []
    two_classes = len(set(labels)) == 2
    if not two_classes:
        print("Only one training label is present. Using a constant classifier.")
    configurations = ([(strength, weight) for weight in ("unweighted", "balanced")
                       for strength in (1.0, 0.1, 10.0)] if two_classes else [("constant", "constant")])
    for strength, weight in configurations:
        model = (DummyClassifier(strategy="most_frequent") if strength == "constant"
                 else LogisticRegression(C=strength, max_iter=1000,
                                         class_weight="balanced" if weight == "balanced" else None))
        model.fit(train_vectors, labels)
        scores = []
        for vectors, embedding_seconds in validation_vectors:
            start = perf_counter()
            score = gemini_score(model, vectors)
            scores.append((score, embedding_seconds + perf_counter() - start))
        for row, label, (score, _) in zip(validation, validation_labels, scores, strict=True):
            probability_records.append({
                "subject": row["subject"], "question": row["question"], "label": label,
                "class_weight": weight, "C": strength, "p_gemini": score, "p_groq": 1 - score,
                "prediction_at_0_5": threshold_provider(score, 0.5),
            })
        # Each distinct validation score can change the routing decisions.
        for threshold in sorted({0.5, *(score for score, _ in scores)}):
            metrics = validation_metrics(validation, scores, validation_labels, threshold, strength, weight)
            candidates.append((metrics, model))
    for threshold in (1.01, 0.0):
        baseline = validation_metrics(validation, [(0, 0)] * len(validation), validation_labels, threshold, None)
        candidates.append((baseline, None))
    best_correct = max(row["correct_count"] for row, _ in candidates)
    accuracy_floor = max(0, best_correct - args.validation_error_budget)
    eligible = (candidate for candidate in candidates if candidate[0]["correct_count"] >= accuracy_floor)
    selected, classifier = min(eligible, key=lambda candidate: (
        candidate[0]["mean_estimated_usd"], -candidate[0]["correct_count"],
        candidate[0]["mean_latency_s"],
    ))
    groq_accuracy = next(row["accuracy"] for row, _ in candidates if row["strategy"] == BASELINES["groq"])
    sweep = pd.DataFrame([
        row | {"accuracy_delta_vs_groq": row["accuracy"] - groq_accuracy,
               "eligible": row["correct_count"] >= accuracy_floor, "selected": row is selected}
        for row, _ in candidates
    ])
    sweep.to_csv(output_dir / "validation_thresholds.csv", index=False)
    pd.DataFrame(probability_records).to_csv(output_dir / "validation_probabilities.csv", index=False)
    plot_validation(output_dir, sweep, accuracy_floor / len(validation))
    label_records, audit_records = [], []
    for split, subset in (("train", training), ("validation", validation), ("test", test)):
        counts = Counter(preferred_provider(row, args.usd_per_second) for row in subset)
        label_records.append({"split": split, **{provider: counts[provider] for provider in MODELS}})
        for provider in MODELS:
            observations = [row[provider] for row in subset]
            audit_records.append({
                "split": split, "provider": provider, "questions": len(subset),
                "parsed": sum(result["answer"] is not None for result in observations),
                "correct": sum(result["correct"] for result in observations),
                "length_stops": sum((result.get("finish_reason") or "").endswith("MAX_TOKENS") for result in observations)
                if provider == "gemini" else None,
            })
    pd.DataFrame(label_records).to_csv(output_dir / "label_counts.csv", index=False)
    pd.DataFrame(audit_records).to_csv(output_dir / "parser_audit.csv", index=False)
    print(f"Split sizes: {len(training)} train, {len(validation)} validation, {len(test)} test.")
    print(pd.DataFrame(label_records).to_string(index=False))
    print(f"Selected {selected['strategy']} with validation accuracy {selected['accuracy']:.1%}, "
          f"Gemini threshold {selected['gemini_threshold']:g}, C={selected['C']}, "
          f"class weight={selected['class_weight']}.")
    artifact = {"embedder": EMBEDDER, "classifier": classifier, "threshold": selected["gemini_threshold"],
                "class_weight": selected["class_weight"], "models": MODELS}
    joblib.dump(artifact, output_dir / "router.joblib")
    evaluate(output_dir, test, encoder, classifier, artifact["threshold"])


def plot_validation(output_dir, sweep, accuracy_floor):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for weight, points in sweep[sweep["strategy"] == ROUTER].groupby("class_weight"):
        axis.scatter(points["groq_pct"], 100 * points["accuracy"], s=15, alpha=0.5, label=weight)
    fixed = sweep[sweep["strategy"] != ROUTER]
    axis.scatter(fixed["groq_pct"], 100 * fixed["accuracy"], marker="s", label="Fixed model")
    axis.axhline(100 * accuracy_floor, color="gray", linestyle="--", label="Accuracy floor")
    selected = sweep[sweep["selected"]]
    axis.scatter(selected["groq_pct"], 100 * selected["accuracy"], marker="*", s=180, label="Selected")
    axis.set(xlabel="Requests sent to Groq (%)", ylabel="Answer accuracy (%)",
             title="Validation accuracy versus Groq usage")
    axis.legend()
    fig.savefig(output_dir / "accuracy_vs_groq_usage.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    classifier_policies = sweep[sweep["strategy"] == ROUTER]
    baselines = sweep[sweep["strategy"] != ROUTER]
    selected = sweep[sweep["selected"]]
    for axis, column, label in zip(
        axes, ("mean_estimated_usd", "mean_latency_s"),
        ("Mean estimated paid-tier cost (USD)", "Mean latency (s)"), strict=True,
    ):
        axis.scatter(classifier_policies[column], 100 * classifier_policies["accuracy"],
                     s=14, alpha=0.45, label=ROUTER)
        for _, baseline in baselines.iterrows():
            axis.scatter(baseline[column], 100 * baseline["accuracy"], marker="s", label=baseline["strategy"])
        axis.scatter(selected[column], 100 * selected["accuracy"], marker="*", s=140, label="Selected")
        axis.set(xlabel=label, ylabel="Validation accuracy (%)")
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    fig.savefig(output_dir / "validation_tradeoffs.png", dpi=160)
    plt.close(fig)



def evaluate(run_dir, test, encoder, classifier, threshold, *, difficulty=False):
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = []
    router_name = DIFFICULTY_ROUTER if difficulty else ROUTER
    for row in test:
        routing_seconds = 0.0
        difficulty_label = None
        reason = None
        if difficulty:
            start = perf_counter()
            selected, difficulty_label, reason = difficulty_route(row["question"], row["choices"])
            routing_seconds = perf_counter() - start
        elif classifier is not None:
            start = perf_counter()
            selected = threshold_provider(gemini_score(classifier, encode(encoder, [row])), threshold)
            routing_seconds = perf_counter() - start
        else:
            selected = threshold_provider(0, threshold)
        for strategy, provider in [(name, key) for key, name in BASELINES.items()] + [(router_name, selected)]:
            result = row[provider]
            records.append({
                "strategy": strategy, "provider": provider, "question": row["question"],
                "subject": row["subject"], "gold": row["gold"], "answer": result["answer"],
                "correct": result["correct"], "estimated_usd": result["estimated_usd"],
                "prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                "cached_input_tokens": result.get("cached_input_tokens"),
                "thinking_tokens": result.get("thinking_tokens"),
                "latency_s": result["latency_s"] + (routing_seconds if strategy == router_name else 0),
                **({"difficulty": difficulty_label if strategy == router_name else None,
                    "routing_reason": reason if strategy == router_name else None} if difficulty else {}),
            })

    results = pd.DataFrame(records)
    results.to_csv(run_dir / "held_out_predictions.csv", index=False)
    aggregations = {
        "questions": ("correct", "size"), "accuracy": ("correct", "mean"),
        "mean_latency_s": ("latency_s", "mean"), "mean_estimated_usd": ("estimated_usd", "mean"),
        "total_estimated_usd": ("estimated_usd", "sum"),
    }
    def summarize(groups):
        metrics = groups.agg(**aggregations)
        for provider in MODELS:
            metrics[f"{provider}_pct"] = groups["provider"].agg(lambda selected: 100 * selected.eq(provider).mean())
        return metrics

    def add_savings(metrics, baseline_cost):
        cost = metrics["total_estimated_usd"]
        metrics["estimated_savings_vs_groq_usd"] = baseline_cost - cost
        metrics["estimated_savings_vs_groq_pct"] = 100 * (baseline_cost - cost) / baseline_cost

    metrics = summarize(results.groupby("strategy", sort=False))
    groq_cost = metrics.loc[BASELINES["groq"], "total_estimated_usd"]
    add_savings(metrics, groq_cost if groq_cost else float("nan"))
    metrics.to_csv(run_dir / "metrics.csv")
    subject_metrics = summarize(results.groupby(["subject", "strategy"], sort=False))
    subject_baselines = subject_metrics.xs(BASELINES["groq"], level="strategy")["total_estimated_usd"]
    baseline_costs = subject_metrics.index.get_level_values("subject").map(subject_baselines).to_numpy()
    add_savings(subject_metrics, pd.Series(baseline_costs, index=subject_metrics.index).replace(0, float("nan")))
    subject_metrics.to_csv(run_dir / "subject_metrics.csv")
    routed = results.loc[results["strategy"] == router_name]
    choices = pd.crosstab(routed["subject"], routed["provider"]).reindex(columns=list(MODELS), fill_value=0)
    choices.loc["overall"] = choices.sum()
    for provider in MODELS:
        choices[f"{provider}_pct"] = 100 * choices[provider] / choices[list(MODELS)].sum(axis=1)
    choices.to_csv(run_dir / "routing_decisions.csv")
    print(metrics.to_string(float_format=lambda value: f"{value:.8f}"))
    print("Router choices:", choices.loc["overall"].to_dict())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    colors = ["#25716f", "#7e567b", "#315da8"]
    panels = [
        ("accuracy", "Answer accuracy"), ("mean_latency_s", "Mean latency (s)"),
        ("mean_estimated_usd", "Mean estimated cost (USD)"),
        ("estimated_savings_vs_groq_pct", "Estimated savings vs Always Groq (%)"),
    ]
    for axis, (column, title) in zip(axes.flat, panels):
        axis.bar(metrics.index, metrics[column], color=colors)
        axis.set_title(title)
        axis.ticklabel_format(axis="y", style="plain")
        axis.tick_params(axis="x", labelrotation=15)
    axes[0, 0].set_ylim(0, 1)
    usage = axes[1, 1]
    usage.bar(metrics.index, metrics["gemini_pct"], color=colors[0], label="Gemini")
    usage.bar(metrics.index, metrics["groq_pct"], bottom=metrics["gemini_pct"], color=colors[1], label="Groq")
    usage.set(ylim=(0, 100), title="Provider usage (%)")
    usage.tick_params(axis="x", labelrotation=15)
    usage.legend()
    axes[1, 2].axis("off")
    fig.savefig(run_dir / "comparison.png", dpi=160)
    plt.close(fig)


def ask(args):
    if args.policy == "difficulty":
        provider, difficulty, reason = difficulty_route(args.question, args.choices)
    else:
        provider = ml_route(args)
        difficulty = None
        reason = "Validation-selected classifier threshold"
    decision = {"provider": provider, "model": MODELS[provider], "policy": args.policy,
                "reason": reason, "called": False}
    if difficulty is not None:
        decision["difficulty"] = difficulty
    if args.live:
        api = Gemini() if provider == "gemini" else Groq()
        result = api.answer(args.question, args.choices)
        answer = result["answer"]
        answer_text = args.choices[LETTERS.index(answer)] if answer is not None else None
        decision.update(result, called=True, answer_text=answer_text)
    print(json.dumps(decision, indent=2))


def ml_route(args):
    import joblib

    path = args.run_dir / "router.joblib"
    if not path.is_file():
        raise ValueError("Run train before asking a question.")
    artifact = joblib.load(path)
    if artifact.get("models") != MODELS:
        raise ValueError("Use a Gemini/Groq router artifact from the new run directory.")
    classifier = artifact["classifier"]
    threshold = artifact["threshold"]
    if classifier is None:
        provider = threshold_provider(0, threshold)
    else:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(artifact["embedder"])
        row = {"question": args.question, "choices": args.choices}
        provider = threshold_provider(gemini_score(classifier, encode(encoder, [row])), threshold)
    return provider
