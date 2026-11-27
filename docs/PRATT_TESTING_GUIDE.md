# Pratt Person Profiling — Testing & Real-Project Guide

This guide shows how to run the end-to-end Pratt demo (mixed CSV + unstructured bios, five tracks, NetworkX graph signals, and scoring) and how to plug in your real Slate, Raiser's Edge, or spreadsheet exports.

## 1. Quick Start on the Bundled Demo Dataset (Dedicated Test DB)

Use a fresh Postgres database so your default `entity_graph` database stays untouched:

```bash
cd ~/code/entity-graph
source ~/.venvs/entity-graph/bin/activate
scripts/pg-local.sh start

# Create a clean test database on the local port-55432 cluster
createdb -h localhost -p 55432 -U tedngai entity_graph_pratt_demo

# Target the test DB for the rest of this shell
export PG_DB=entity_graph_pratt_demo
export DOC_PROFILE=pratt_people

# 1) Apply schema + migration 007 (entity_facets & assessments)
entity-graph init-db

# 2) Ingest structured CSVs for all 5 tracks (idempotent by file checksum)
entity-graph ingest-table --input data/samples/pratt_demo/alumni.csv --type alumni_donor --source-system raisers_edge
entity-graph ingest-table --input data/samples/pratt_demo/prospects_ug.csv --type prospect_ug --source-system slate
entity-graph ingest-table --input data/samples/pratt_demo/prospects_grad.csv --type prospect_grad --source-system slate
entity-graph ingest-table --input data/samples/pratt_demo/prospects_ce.csv --type prospect_ce --source-system scps_crm
entity-graph ingest-table --input data/samples/pratt_demo/prospects_hs_summer.csv --type prospect_hs_summer --source-system slate

# 3) Ingest unstructured alumni bios into the SAME graph
#    (use EXTRACTION_BACKEND=llm_ie or gliner2 when running against real prose;
#     baseline works offline with zero models for a quick smoke test)
entity-graph run --input data/samples/pratt_demo/bios --no-validate

# 4) Derive/enrich facets from unstructured facts (never overwrites CRM scalars)
entity-graph sync-facets

# 5) Score all alumni donors and all 4 prospective student tracks
entity-graph assess

# 6) Inspect unified person dossiers (multiple facets + facts + scores on ONE person)
entity-graph profile --name "Maya Vance"        # holds BOTH prospect_hs_summer + prospect_ug + legacy link to Elena Vance
entity-graph profile --name "Marcus Sterling"   # high-capacity / low-affinity cultivate_warm target with warm-intro path
entity-graph profile --name "Elena Vance"       # priority_major trustee + legacy parent

# 7) Interactive NetworkX visualization
entity-graph visualize --out out/pratt_demo_graph.html
```

## 2. Plugging In Real Project Files (Slate / Raiser's Edge / Spreadsheets)

### Option A: Match the default column names
Any CSV/TSV/JSON/JSONL with standard columns (`name` or `first_name` + `last_name`, `record_id`, `funnel_stage`, `target_program`, etc.) works directly with `--type <facet_type>`. Any unrecognized columns are automatically preserved in `entity_facets.properties` (via `extra`) so nothing is lost.

### Option B: Map your real CRM headers with a JSON mapping file
Create a small JSON file (e.g. `slate_ug_mapping.json`) — you do not need to edit Python code:

```json
{
  "facet_type": "prospect_ug",
  "source_system": "slate_prod",
  "extend_defaults": true,
  "record_id_column": "Slate Ref ID",
  "first_name_column": "First",
  "last_name_column": "Last",
  "facet_key_columns": ["Entry Term"],
  "field_map": {
    "Entry Term": "target_entry_term",
    "Application Status": "funnel_stage",
    "Academic Interest": "target_program_names",
    "High School Name": "high_school_name",
    "Portfolio Review": "portfolio_status",
    "Interaction Count": "touchpoint_count"
  },
  "relations": [
    {"column": "Academic Interest", "relation": "INTERESTED_IN", "target_type": "PROGRAM", "offered_by_institution": true},
    {"column": "High School Name", "relation": "EDUCATED_AT", "target_type": "ORG", "multi": false},
    {"column": "Events Attended", "relation": "PARTICIPATED_IN", "target_type": "EVENT"}
  ]
}
```

Then ingest:

```bash
entity-graph ingest-table --input path/to/real_slate_export.csv --mapping slate_ug_mapping.json
entity-graph assess --spec prospect_ug_likelihood
```

### Unstructured documents (news, alumni magazines, bios, PDFs)
Place `.txt`, `.md`, or `.pdf` files in a folder and run with `DOC_PROFILE=pratt_people`:

```bash
DOC_PROFILE=pratt_people EXTRACTION_BACKEND=llm_ie GATE_BACKEND=llm CHUNK_MODE=structure \
  entity-graph run --input path/to/alumni_articles/
entity-graph sync-facets
entity-graph assess
```

## 3. Useful SQL Queries on the Live Database

```sql
-- Top major-gift cultivation targets (high capacity, lower affinity)
SELECT entity_name, score, band, coverage, rationale
FROM v_entity_assessments
WHERE spec_name = 'donor_propensity' AND band IN ('priority_major', 'cultivate_warm')
ORDER BY score DESC;

-- People holding multiple facets (e.g. Pre-College Summer -> UG pipeline)
SELECT entity_name, array_agg(facet_type ORDER BY facet_type) AS facets
FROM v_entity_facets
GROUP BY entity_id, entity_name
HAVING count(*) > 1;
```
