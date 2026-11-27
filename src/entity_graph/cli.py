"""entity-graph command line interface.

Run from the repo root so db/schema.sql and .env resolve. Heavy imports are
lazy so `entity-graph --help` works with only the base dependencies.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="entity-graph",
        description="Extract entities/relationships from unstructured documents, "
                    "store key facts in PostgreSQL, analyze and visualize with NetworkX.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument(
        "-c", "--config", default=None,
        help="path to portable project config (entity_graph.yaml or .json); "
             "also configurable via ENTITY_GRAPH_CONFIG",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="apply db/schema.sql to the database")

    sub.add_parser("profiles", help="list document profiles (select with DOC_PROFILE)")

    p_pre = sub.add_parser(
        "preprocess",
        help="clean OCR text and write it out (no database; useful for inspection)",
    )
    p_pre.add_argument("--input", required=True, help="OCR document to clean")
    p_pre.add_argument("--out", required=True, help="path to write the cleaned text")

    p_ingest = sub.add_parser("ingest", help="load documents into the documents table")
    p_ingest.add_argument("--input", default="data/samples", help="directory of documents")

    p_extract = sub.add_parser("extract", help="run the extraction backend over new documents")
    p_extract.add_argument("--force", action="store_true", help="re-extract all documents")
    p_extract.add_argument("--input", default=None,
                           help="ingest this directory first (optional)")
    p_extract.add_argument("--escalate", action="store_true",
                           help="escalate uncertain documents to the LLM (needs an LLM key)")

    sub.add_parser("resolve", help="link unresolved mentions to canonical entities")

    sub.add_parser("curator", help="list uncertain entity pairs queued by Jev alignment")

    p_curate = sub.add_parser(
        "curate",
        help="merge duplicates / hide non-actors from a JSON curation file (never deletes)",
    )
    p_curate.add_argument("--file", default=None,
                          help='JSON: {"merges": [[winner, loser], ...], "hide": [name, ...]}')
    p_curate.add_argument("--defaults", action="store_true",
                          help="also hide the document profile's generic non-actors")
    p_curate.add_argument("--dry-run", action="store_true",
                          help="report what would change without applying it")

    p_build = sub.add_parser("build", help="promote relation proposals into relationships + facts")
    p_build.add_argument("--no-validate", action="store_true",
                         help="skip Jev relation validation (promote on extractor confidence)")

    sub.add_parser("dates", help="fill fact valid_from/valid_to from evidence (undated facts only)")

    p_probe = sub.add_parser(
        "probe", help="fast extraction recall on the windows holding gold evidence (no DB)"
    )
    p_probe.add_argument("--gold", required=True, help="JSONL gold facts")
    p_probe.add_argument("--text", required=True, help="the document the gold file quotes")
    p_probe.add_argument("--gate", action="store_true",
                         help="also send gold-matching proposals to the relation gate")
    p_probe.add_argument("-v", "--verbose", action="store_true", help="list every gold fact")

    p_retype = sub.add_parser(
        "retype", help="set each entity's type by majority vote of its mentions (D27)"
    )
    p_retype.add_argument("--retire-facts", action="store_true",
                          help="mark facts the new types forbid as not current")
    p_retype.add_argument("--dry-run", action="store_true", help="report without writing")

    sub.add_parser("analyze", help="NetworkX report (degree, betweenness, communities)")

    p_viz = sub.add_parser("visualize", help="interactive HTML graph via pyvis")
    p_viz.add_argument("--out", default=None, help="output path (default out/graph.html)")

    p_run = sub.add_parser("run", help="full pipeline: ingest -> extract -> resolve -> build")
    p_run.add_argument("--input", default="data/samples", help="directory of documents")
    p_run.add_argument("--no-validate", action="store_true",
                       help="skip Jev relation validation")
    p_run.add_argument("--escalate", action="store_true",
                       help="escalate uncertain documents to the LLM (needs an LLM key)")

    p_eval = sub.add_parser(
        "eval",
        help="score predictions against the gold fact set (does not tune thresholds)",
    )
    p_eval.add_argument(
        "--gold",
        default=None,
        help="JSONL gold facts (fact / nonfact / trap); default: the document "
             "profile's gold file",
    )
    p_eval.add_argument(
        "--predictions",
        default=None,
        help="JSON list or JSONL of {subject, relation, object} triples",
    )
    p_eval.add_argument(
        "--sample",
        default=None,
        help="source text used to check that gold evidence quotes are substrings",
    )
    p_eval.add_argument(
        "--from-db",
        action="store_true",
        help="score current facts already stored in Postgres",
    )


    p_claims = sub.add_parser(
        "claims",
        help="extract a claim ledger (propositions + quotes + offsets) for review",
    )
    p_claims.add_argument("--input", default=None,
                          help="file or directory to ingest before extracting")
    p_claims.add_argument("--doc-id", type=int, action="append", default=None,
                          help="document id to process (repeatable; default: all)")
    p_claims.add_argument("--limit", type=int, default=None,
                          help="max chunks to process per document (pilot mode)")
    p_claims.add_argument("--restart", action="store_true",
                          help="re-process chunks that already have claims")
    p_claims.add_argument("--stats", action="store_true",
                          help="print the ledger summary and exit")

    p_table = sub.add_parser(
        "ingest-table",
        help="ingest structured CSV/TSV/JSON/JSONL records into entities, facets, and graph facts",
    )
    p_table.add_argument("--input", required=True, help="path to CSV, TSV, JSON, or JSONL file")
    p_table.add_argument(
        "--type", dest="facet_type", default=None,
        help="facet type: alumni_donor | prospect_ug | prospect_grad | prospect_ce | prospect_hs_summer",
    )
    p_table.add_argument(
        "--mapping", default=None,
        help="optional JSON column-mapping file (overrides/extends defaults for real CRM exports)",
    )
    p_table.add_argument(
        "--source-system", default=None,
        help="optional source label stored in provenance (e.g. slate, raisers_edge)",
    )
    p_table.add_argument(
        "--force", action="store_true",
        help="re-ingest even if file checksum is already in documents",
    )

    sub.add_parser(
        "sync-facets",
        help="derive or enrich entity_facets from current graph facts (unstructured + structured)",
    )

    p_assess = sub.add_parser(
        "assess",
        help="compute and persist evidence-backed donor and prospect likelihood scores",
    )
    p_assess.add_argument(
        "--spec", action="append", default=None,
        help="assessment spec name (repeatable; default: all registered specs)",
    )
    p_assess.add_argument(
        "--limit", type=int, default=25,
        help="max ranked people shown per spec (default 25)",
    )

    p_prof = sub.add_parser(
        "profile",
        help="print a unified person dossier (aliases, facets, assessments, and graph facts)",
    )
    p_prof.add_argument("--name", required=True, help="person canonical name or alias")

    p_init_cfg = sub.add_parser(
        "init-config",
        help="generate a starter entity_graph.yaml project config in any project directory",
    )
    p_init_cfg.add_argument("--out", default="entity_graph.yaml", help="output YAML path")
    p_init_cfg.add_argument("--db", default="my_project_graph", help="PostgreSQL database name")
    p_init_cfg.add_argument("--host", default="localhost", help="PostgreSQL host")
    p_init_cfg.add_argument("--port", type=int, default=55432, help="PostgreSQL port")
    p_init_cfg.add_argument("--user", default="tedngai", help="PostgreSQL user")
    p_init_cfg.add_argument("--profile", default="general", help="document profile name")
    p_init_cfg.add_argument("--embed-url", default="http://127.0.0.1:8000/v1/embeddings")
    p_init_cfg.add_argument("--embed-model", default="BAAI/bge-m3")
    p_init_cfg.add_argument("--enable-embeddings", action="store_true")
    p_init_cfg.add_argument("--enable-decision-model", action="store_true")

    p_doc = sub.add_parser(
        "doctor",
        help="preflight check Postgres, schema path, LLM, decision model, and embedding endpoints",
    )
    p_doc.add_argument(
        "--no-ping", action="store_true",
        help="check Postgres and config only without sending test HTTP calls to LLM/embedding APIs",
    )

    p_emb = sub.add_parser(
        "embed",
        help="compute/refresh entity and fact embeddings using the configured /v1/embeddings endpoint",
    )
    p_emb.add_argument("--force", action="store_true", help="re-embed unchanged rows")

    p_search = sub.add_parser(
        "search",
        help="hybrid semantic + 1-hop graph search (falls back to pg_trgm if embeddings are disabled)",
    )
    p_search.add_argument("--query", required=True, help="natural-language or keyword query")
    p_search.add_argument("--top-k", type=int, default=8, help="max entities/facts returned")
    p_search.add_argument("--hops", type=int, default=1, help="graph expansion hops (0 or 1)")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "init-config":
        from .preflight import scaffold_project_config
        written = scaffold_project_config(
            args.out,
            pg_host=args.host,
            pg_port=args.port,
            pg_db=args.db,
            pg_user=args.user,
            doc_profile=args.profile,
            embed_url=args.embed_url,
            embed_model=args.embed_model,
            embed_enabled=args.enable_embeddings,
            dm_enabled=args.enable_decision_model,
        )
        print(f"Wrote starter project config to {written}")
        return 0

    from .config import load_config
    config = load_config(args.config)
    if config.domain_plugins:
        from .plugins import load_domain_plugins
        load_domain_plugins(config.domain_plugins, base_dir=config.project_dir)
    if getattr(args, "escalate", False):
        from dataclasses import replace

        config = replace(config, escalate=True)

    if args.command == "init-db":
        from .db import apply_schema
        apply_schema(config)
        print(f"Schema applied to {config.pg_db}@{config.pg_host}:{config.pg_port}")

    elif args.command == "profiles":
        from .doc_profiles import PROFILES
        for profile in PROFILES.values():
            marker = "*" if profile.name == config.doc_profile else " "
            relations = ", ".join(
                spec.name for spec in profile.ontology.relation_specs
            )
            print(f"{marker} {profile.name}: {profile.description}")
            print(f"    modules: {', '.join(profile.modules)}")
            print(f"    relations: {relations}")
            print(f"    skipped-window patterns: {len(profile.skip_window_patterns)}  "
                  f"default hides: {len(profile.default_hide)}  "
                  f"gold: {profile.gold_path or '-'}")

    elif args.command == "ingest":
        from .ingest import ingest_directory
        docs = ingest_directory(args.input, config)
        print(f"Ingested {len(docs)} new document(s) from {args.input}")

    elif args.command == "preprocess":
        from .preprocess import clean_ocr_text, looks_like_ocr
        src = Path(args.input)
        raw = src.read_text(encoding="utf-8", errors="replace")
        cleaned = clean_ocr_text(raw) if looks_like_ocr(raw) else raw
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(cleaned, encoding="utf-8")
        detected = "OCR scaffolding detected" if looks_like_ocr(raw) else "no OCR scaffolding"
        print(f"Wrote {out} ({len(raw)} -> {len(cleaned)} chars; {detected})")

    elif args.command == "extract":
        from .ingest import ingest_directory
        from .pipeline import extract_documents
        if args.input:
            ingest_directory(args.input, config)
        count = extract_documents(config, force=args.force)
        print(f"Extracted {count} document(s) with backend {config.extraction_backend!r}")

    elif args.command == "resolve":
        from .resolve import resolve_unresolved
        print(f"Resolved {resolve_unresolved(config)} mention(s)")

    elif args.command == "curator":
        from .resolve import list_curator_queue
        rows = list_curator_queue(config)
        if not rows:
            print("Curator queue is empty.")
        else:
            print(f"{len(rows)} pair(s) awaiting review:")
            for rid, name_a, type_a, name_b, type_b, score, sidecars in rows:
                print(f"  #{rid}  {name_a!r} ({type_a})  ~?~  {name_b!r} ({type_b})  "
                      f"score={score}  {sidecars}")

    elif args.command == "curate":
        from .curate import CurationSpec, apply_curation, load_curation
        from .doc_profiles import get_document_profile
        if not args.file and not args.defaults:
            print("Give --file curation.json, --defaults, or both.")
            return 1
        spec = load_curation(args.file) if args.file else CurationSpec()
        if args.defaults:
            defaults = get_document_profile(config.doc_profile).default_hide
            spec.hide = list(dict.fromkeys([*defaults, *spec.hide]))
        summary = apply_curation(spec, config, dry_run=args.dry_run)
        verb = "Would merge" if args.dry_run else "Merged"
        for old_name, new_name in summary["renamed"]:
            print(f"  {'Would rename' if args.dry_run else 'Renamed'}: {old_name!r} -> {new_name!r}")
        for winner, loser, result in summary["merged"]:
            print(f"  {verb}: {loser!r} -> {winner!r}  {result}")
        for name in summary["hidden"]:
            print(f"  {'Would hide' if args.dry_run else 'Hid'}: {name!r}")
        for name in summary["unhidden"]:
            print(f"  {'Would unhide' if args.dry_run else 'Unhid'}: {name!r}")
        for item in summary["missing"]:
            print(f"  MISSING: {item}")

    elif args.command == "build":
        from .pipeline import build
        built = build(config, validate=not args.no_validate)
        print(f"Built {built} relationship(s) from proposals")

    elif args.command == "dates":
        from .graph_store import backfill_fact_dates
        print(f"Dated {backfill_fact_dates(config)} fact(s) from their evidence")

    elif args.command == "probe":
        from .extract.base import get_extractor
        from .probe import format_probe, gate_probe, probe
        extractor = get_extractor(config.extraction_backend, config)
        text = Path(args.text).read_text(encoding="utf-8")
        result = probe(args.gold, text, config, extractor)
        print(format_probe(result, verbose=args.verbose))
        if args.gate:
            print(gate_probe(result, config))

    elif args.command == "retype":
        from .graph_store import retype_entities
        changes, illegal = retype_entities(
            config, retire_facts=args.retire_facts, dry_run=args.dry_run
        )
        verb = "Would retype" if args.dry_run else "Retyped"
        print(f"{verb} {len(changes)} entit{'y' if len(changes) == 1 else 'ies'}")
        for _, name, old, new in changes[:40]:
            print(f"  {name!r}: {old} -> {new}")
        action = "retired" if args.retire_facts and not args.dry_run else "found"
        print(f"{len(illegal)} current fact(s) the entity types forbid ({action})")
        for _, src, relation, dst, src_type, dst_type in illegal[:40]:
            print(f"  {src} [{src_type}] {relation} {dst} [{dst_type}]")

    elif args.command == "analyze":
        from .analyze import analyze_graph, format_report
        from .graph_store import load_graph
        graph = load_graph(config)
        if graph.number_of_nodes() == 0:
            print("Graph is empty — run `entity-graph run --input data/samples` first.")
            return 1
        print(format_report(analyze_graph(graph)))

    elif args.command == "visualize":
        from .graph_store import load_graph
        from .visualize import visualize_graph
        out = args.out or str(config.out_dir / "graph.html")
        path = visualize_graph(load_graph(config), out)
        print(f"Visualization written to {path}")

    elif args.command == "run":
        from .analyze import analyze_graph, format_report
        from .graph_store import load_graph
        from .pipeline import run_pipeline
        summary = run_pipeline(args.input, config, validate=not args.no_validate)
        print("Pipeline summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        graph = load_graph(config)
        if graph.number_of_nodes():
            print()
            print(format_report(analyze_graph(graph)))

    elif args.command == "claims":
        return _claims(args, config)
    elif args.command == "eval":
        return _eval(args, config)
    elif args.command == "ingest-table":
        from .structured_ingest import ingest_structured_file
        if not args.facet_type and not args.mapping:
            print("Provide --type <facet_type> or --mapping <mapping.json>.")
            return 2
        summary = ingest_structured_file(
            args.input,
            facet_type=args.facet_type,
            mapping_path=args.mapping,
            source_system=args.source_system,
            config=config,
            force=args.force,
        )
        if summary["skipped_duplicate"]:
            print(f"Skipped {args.input} (already ingested as document {summary['document_id']})")
        else:
            print(
                f"Ingested {summary['records']} record(s) from {args.input} "
                f"(doc {summary['document_id']}): {summary['facets_upserted']} facet(s), "
                f"{summary['facts_recorded']} fact(s)"
            )
    elif args.command == "sync-facets":
        from .facets import sync_facets_from_facts
        summary = sync_facets_from_facts(config)
        print(
            f"Synced {summary['facets_synced']} facet(s) from facts "
            f"({summary['new_alumni_facets']} new alumni, "
            f"{summary['new_prospect_facets']} new prospect)"
        )
    elif args.command == "assess":
        from .assessments import format_assessment_table, run_assessments
        rows = run_assessments(config, spec_names=args.spec)
        print(format_assessment_table(rows, limit=args.limit))
    elif args.command == "profile":
        from .assessments import format_person_dossier, get_person_dossier
        dossier = get_person_dossier(config, args.name)
        if dossier is None:
            print(f"No live entity found matching {args.name!r}")
            return 1
        print(format_person_dossier(dossier))
    elif args.command == "doctor":
        from .preflight import format_preflight_report, run_preflight
        report = run_preflight(config, ping_remote=not args.no_ping)
        print(format_preflight_report(report))
        if any(info.get("status") == "error" for info in report.values()):
            return 1
    elif args.command == "embed":
        from .embeddings import embed_graph
        summary = embed_graph(config, force=args.force)
        print(
            f"Embedded with {summary['model']}: "
            f"{summary['entities_embedded']} entities (+{summary['entities_skipped']} cached), "
            f"{summary['facts_embedded']} facts (+{summary['facts_skipped']} cached)"
        )
    elif args.command == "search":
        from .embeddings import format_search_results, hybrid_search
        res = hybrid_search(config, args.query, top_k=args.top_k, hops=args.hops)
        print(format_search_results(res))
    return 0


def _claims(args, config) -> int:
    """Extract claims (propositions anchored to verbatim quotes) and summarise."""
    from .claims import document_ids, extract_document_claims

    if args.input:
        from .ingest import ingest_directory, ingest_file, read_document

        p = Path(args.input)
        if p.is_dir():
            ingest_directory(p, config)
        else:
            if read_document(p) is None:
                print(f"unsupported input: {p}")
                return 2
            ingest_file(p, config)

    if args.stats:
        from .db import connect

        with connect(config) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT title, claims, allegations, checkable, unfalsifiable,"
                " doctrinal, rhetorical, verified FROM v_claim_stats"
                " WHERE claims > 0 ORDER BY claims DESC"
            )
            rows = cur.fetchall()
        if not rows:
            print("no claims stored yet")
            return 0
        print(f"{'document':44} {'claims':>6} {'alleg':>6} {'check':>6} "
              f"{'unfals':>6} {'doctr':>6} {'rhet':>6} {'verif':>6}")
        for r in rows:
            title = (r[0] or "untitled")[:43]
            print(f"{title:44} {r[1]:>6} {r[2]:>6} {r[3]:>6} {r[4]:>6} "
                  f"{r[5]:>6} {r[6]:>6} {r[7]:>6}")
        return 0

    targets = args.doc_id or [d for d, _ in document_ids(config)]
    if not targets:
        print("no documents in the database; pass --input <file|dir>")
        return 2

    total = 0
    for doc_id in targets:
        stats = extract_document_claims(
            doc_id, config, limit_chunks=args.limit, restart=args.restart
        )
        print(
            f"doc {doc_id}: {stats.chunks} chunks, {stats.processed} processed, "
            f"{stats.stored} claims stored, {stats.rejected_unlocated} quotes "
            f"unlocated, {stats.errors} chunk errors"
        )
        total += stats.stored
    print(f"total claims stored: {total}")
    return 0


def _eval(args, config) -> int:
    """Validate the gold file and, if predictions are given, score them.

    Never writes RELATION_VALIDATION_THRESHOLD. A sweep is printed so a later
    decision record can justify a change.
    """
    from .eval_facts import (
        evidence_missing,
        format_report,
        load_gold,
        load_predictions,
        score_predictions,
        threshold_sweep,
    )
    from .extract.jev import RELATION_VALIDATION_THRESHOLD

    from .doc_profiles import get_document_profile

    gold_path = Path(
        args.gold
        or get_document_profile(config.doc_profile).gold_path
        or "data/gold/greengrid_partnership.jsonl"
    )
    if not gold_path.exists():
        print(f"Gold file not found: {gold_path}")
        return 1
    gold = load_gold(gold_path)

    sample = Path(args.sample) if args.sample else None
    if sample is None and gold and gold[0].doc:
        candidate = Path("data/samples") / Path(gold[0].doc).name
        if candidate.exists():
            sample = candidate
    if sample is not None and sample.exists():
        missing = evidence_missing(gold, sample.read_text(encoding="utf-8"))
        if missing:
            print(f"Gold evidence not found in {sample}:")
            for quote in missing:
                print(f"  {quote!r}")
            return 1

    predictions = None
    if args.predictions:
        predictions = load_predictions(args.predictions)
    elif args.from_db:
        predictions = _facts_from_db(config)
        if predictions is None:
            print(format_report(gold, None, None, threshold=RELATION_VALIDATION_THRESHOLD))
            return 1

    if predictions is None:
        print(format_report(gold, None, None, threshold=RELATION_VALIDATION_THRESHOLD))
        if sample is not None and sample.exists():
            print(f"Evidence quotes checked against {sample}.")
        print("Pass --predictions triples.jsonl to score extractor output.")
        return 0

    scored = score_predictions(
        gold, predictions, threshold=RELATION_VALIDATION_THRESHOLD,
    )
    sweep = threshold_sweep(gold, predictions) if any(
        row.get("assertion") is not None for row in predictions
    ) else None
    print(format_report(gold, scored, sweep, threshold=RELATION_VALIDATION_THRESHOLD))
    return 0


def _facts_from_db(config) -> list[dict] | None:
    """Current stored facts as prediction rows. None if Postgres is unreachable."""
    from .db import connect

    try:
        with connect(config) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT se.canonical_name, r.relation, te.canonical_name, d.doc_key
                FROM facts f
                JOIN relationships r ON r.id = f.relationship_id
                JOIN entities se ON se.id = r.source_id
                JOIN entities te ON te.id = r.target_id
                LEFT JOIN documents d ON d.id = f.document_id
                WHERE f.is_current
                """
            )
            rows = cur.fetchall()
    except Exception as exc:  # noqa: BLE001 - offline eval must not require a database
        print(f"Could not read facts from Postgres ({exc}).")
        return None
    return [
        {
            "subject": subject,
            "relation": relation,
            "object": obj,
            "doc": Path(path).name if path else "",
        }
        for subject, relation, obj, path in rows
    ]


if __name__ == "__main__":
    raise SystemExit(main())
