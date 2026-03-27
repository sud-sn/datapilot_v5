"""
DataPilot - Markdown Generator

ARCHITECTURE:
  Python pre-computes EVERYTHING from the schema — table names, column names,
  numeric measures, FK joins, status filter values. Llama's only job is to
  write English descriptions for columns it can interpret, and flag ambiguous
  ones with NEEDS CONTEXT.

  This eliminates hallucination entirely: Llama cannot invent a table called
  FACT_FINANCIAL because every table section header is pre-filled by Python
  before Llama sees the prompt.

  Flow:
    1. _analyze_schema()     - Python extracts all metrics, joins, status values
    2. _build_table_block()  - Python pre-fills each table section template
    3. _build_prompt()       - Assembles the full prompt with pre-filled sections
    4. Llama fills in ONLY the English description fields and NEEDS CONTEXT flags
    5. _extract_markdown()   - Strips markers and returns clean MD
"""
from __future__ import annotations
import logging
import re
from datetime import datetime
from typing import Any

from adapters.base import SchemaContext, TableInfo, ColumnInfo
from knowledge_base.domain_kb import get_domain_context
from llm.model_manager import ModelManager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type helpers
# ---------------------------------------------------------------------------
_NUMERIC_TYPES = {
    "int", "integer", "bigint", "smallint", "tinyint", "byteint",
    "float", "double", "real", "decimal", "numeric", "number",
    "money", "smallmoney", "float4", "float8",
    # normalised names from adapters
    "numeric", "decimal",
}

_TEXT_TYPES = {"text", "varchar", "char", "nvarchar", "nchar", "string"}
_DATE_TYPES = {"date", "timestamp", "datetime", "timestamp_ntz",
               "timestamp_ltz", "timestamp_tz", "time"}
_BOOL_TYPES = {"boolean", "bool", "bit"}


def _is_numeric(col: ColumnInfo) -> bool:
    return col.data_type.lower() in _NUMERIC_TYPES or col.raw_type.lower().split("(")[0].strip() in _NUMERIC_TYPES

def _is_text(col: ColumnInfo) -> bool:
    return col.data_type.lower() in _TEXT_TYPES or col.raw_type.lower().split("(")[0].strip() in _TEXT_TYPES

def _is_date(col: ColumnInfo) -> bool:
    return col.data_type.lower() in _DATE_TYPES or col.raw_type.lower().split("(")[0].strip() in _DATE_TYPES

def _is_id_col(name: str) -> bool:
    n = name.upper()
    return n.endswith("_ID") or n == "ID"

def _is_fact_table(table: TableInfo) -> bool:
    return table.name.upper().startswith("FACT_")

def _is_dim_table(table: TableInfo) -> bool:
    return table.name.upper().startswith("DIM_")

def _samples_str(col: ColumnInfo, limit: int = 5) -> str:
    if not col.sample_values:
        return "—"
    return ", ".join(repr(str(v)) for v in col.sample_values[:limit])

def _status_values(col: ColumnInfo) -> list[str]:
    return [str(v) for v in col.sample_values[:10] if v is not None]


# ---------------------------------------------------------------------------
# Schema analyser — Python does the analysis, not the LLM
# ---------------------------------------------------------------------------

def _analyze_schema(schema: SchemaContext) -> dict[str, Any]:
    """
    Pre-compute everything the LLM would otherwise have to guess:
      - numeric measure columns per fact table (→ key metrics)
      - name columns per dim table (longest-valued VARCHAR, non-ID)
      - status columns (low-cardinality VARCHAR with known status values)
      - date columns
      - FK relationships (from schema.relationships)
      - status filter values (from sample_values)

    Returns a dict keyed by table name.
    """
    analysis: dict[str, dict] = {}

    for table in schema.tables:
        tbl: dict[str, Any] = {
            "is_fact":       _is_fact_table(table),
            "is_dim":        _is_dim_table(table),
            "pk_cols":       [],
            "fk_cols":       [],
            "numeric_cols":  [],   # measure candidates
            "text_cols":     [],
            "date_cols":     [],
            "bool_cols":     [],
            "status_cols":   [],   # low-cardinality text cols likely used as filters
            "name_cols":     [],   # high-cardinality text cols likely used as labels
            "id_cols":       [],
            "key_metrics":   [],   # pre-computed SQL metric lines
            "status_filters": [],  # pre-computed always-exclude suggestions
            "joins":         [],   # (fk_col, ref_table, ref_col)
        }

        for col in table.columns:
            cn = col.name

            if col.is_primary_key:
                tbl["pk_cols"].append(cn)
            if col.is_foreign_key:
                tbl["fk_cols"].append(cn)

            if _is_id_col(cn):
                tbl["id_cols"].append(cn)
            elif _is_numeric(col):
                tbl["numeric_cols"].append(cn)
            elif _is_date(col):
                tbl["date_cols"].append(cn)
            elif col.data_type.lower() in _BOOL_TYPES:
                tbl["bool_cols"].append(cn)
            elif _is_text(col):
                sv = _status_values(col)
                # Status-like: <= 8 distinct values OR name contains STATUS/FLAG/TYPE/CLASS
                status_keywords = {"STATUS", "FLAG", "TYPE", "CLASS", "CATEGORY", "STATE",
                                   "RESULT", "INDICATOR", "BUCKET", "TIER", "GRADE"}
                if (len(sv) <= 8 and sv) or any(kw in cn.upper() for kw in status_keywords):
                    tbl["status_cols"].append((cn, sv))
                else:
                    tbl["text_cols"].append(cn)

        # FK joins from schema relationships graph
        rels = schema.relationships.get(table.name, [])
        for fk_col, ref_tbl, ref_col in rels:
            tbl["joins"].append((fk_col, ref_tbl, ref_col))

        # ── Key metrics for FACT tables ──────────────────────────────────
        if tbl["is_fact"]:
            tbl_upper = table.name.upper()

            # Status filter column — use first status col that has "status" or "fill" etc
            status_col = None
            status_val = None
            for sc, sv in tbl["status_cols"]:
                if sv:
                    status_col = sc
                    # Prefer "Dispensed", "Released", "Settled", "Completed", "Active"
                    good = [v for v in sv if v.lower() in
                            {"dispensed", "released", "settled", "completed", "active",
                             "delivered", "paid", "approved", "success"}]
                    status_val = good[0] if good else sv[0]
                    break

            filt_str = f"{status_col} = '{status_val}'" if status_col and status_val else "Status = 'Active'"

            for nc in tbl["numeric_cols"]:
                ncu = nc.upper()

                # Pick aggregation function based on column name semantics
                if any(kw in ncu for kw in {"PCT", "RATIO", "RATE", "AVG", "PERCENT",
                                             "MARGIN", "YIELD", "WASTE", "LTV", "DTI"}):
                    agg = "AVG"
                elif any(kw in ncu for kw in {"QTY", "COUNT", "NUM_", "NUMBER"}):
                    agg = "SUM"
                else:
                    agg = "SUM"

                # Human-friendly metric name from column name
                label = nc.replace("_", " ").replace("USD", "").replace("PCT", "%").strip().title()

                tbl["key_metrics"].append({
                    "label":  label,
                    "sql":    f"{agg}({nc})",
                    "filter": filt_str,
                })

            # COUNT metric
            pk = tbl["pk_cols"][0] if tbl["pk_cols"] else (table.columns[0].name if table.columns else "ID")
            tbl["key_metrics"].insert(0, {
                "label":  f"Total {table.name.replace('FACT_','').replace('_',' ').title()} Count",
                "sql":    f"COUNT({pk})",
                "filter": filt_str,
            })

            # Status filter suggestions
            for sc, sv in tbl["status_cols"]:
                bad = [v for v in sv if v.lower() in
                       {"cancelled", "rejected", "failed", "inactive",
                        "recalled", "voided", "error", "test", "fraud"}]
                for b in bad:
                    tbl["status_filters"].append(f"{sc} != '{b}'")

        # ── Key metrics for DIM tables ────────────────────────────────────
        else:
            pk = tbl["pk_cols"][0] if tbl["pk_cols"] else table.columns[0].name
            tbl["key_metrics"].append({
                "label":  f"Total {table.name.replace('DIM_','').replace('_',' ').title()} Count",
                "sql":    f"COUNT(DISTINCT {pk})",
                "filter": "STATUS = 'Active'" if any(
                    sc.upper() == "STATUS" for sc, _ in tbl["status_cols"]
                ) else "None",
            })

            # Active filter suggestion
            for sc, sv in tbl["status_cols"]:
                if "Active" in sv:
                    tbl["status_filters"].append(f"{sc} != 'Inactive'")

        analysis[table.name] = tbl

    return analysis


# ---------------------------------------------------------------------------
# Pre-filled table block builder
# ---------------------------------------------------------------------------

def _build_table_block(table: TableInfo, tbl_analysis: dict, schema: SchemaContext) -> str:
    """
    Build a pre-filled template for one table section.
    Every table name, column name, metric SQL, and join is already filled in.
    Llama only fills in the [DESCRIPTION] and [MEANING] placeholders.
    """
    lines = []
    tname = table.name

    lines.append(f"## Table: {tname}")
    lines.append("")
    lines.append("**Overview:**")
    lines.append(f"[Write 2-3 sentences describing what {tname} captures and what one row represents]")
    lines.append("")

    # Key metrics — pre-filled SQL
    lines.append("**Key Metrics:**")
    lines.append("")
    if tbl_analysis["key_metrics"]:
        for m in tbl_analysis["key_metrics"]:
            filt_part = f" — Filter: `{m['filter']}`" if m["filter"] and m["filter"] != "None" else ""
            lines.append(f"- **{m['label']}:** `{m['sql']}`{filt_part}")
    else:
        lines.append("- [No numeric measures identified — add any relevant metrics here]")
    lines.append("")

    # Always exclude — pre-filled from status values
    lines.append("**Always Exclude:**")
    lines.append("")
    if tbl_analysis["status_filters"]:
        for f in tbl_analysis["status_filters"][:4]:
            lines.append(f"- `{f}`")
    else:
        lines.append("- None identified")
    lines.append("")

    # Columns table — every column pre-filled
    lines.append("**Columns:**")
    lines.append("")
    lines.append("| Column | Type | Business Meaning | Notes |")
    lines.append("|--------|------|-----------------|-------|")

    for col in table.columns:
        cn   = col.name
        ctype = col.raw_type.upper().split("(")[0]
        sv   = _samples_str(col)

        # Build a pre-filled note based on what we know structurally
        note_parts = []

        if col.is_primary_key:
            note_parts.append("Primary key")
        if col.is_foreign_key and col.references:
            # Find what this joins to
            for fk_col, ref_tbl, ref_col in tbl_analysis["joins"]:
                if fk_col == cn:
                    note_parts.append(f"FK -> {ref_tbl}.{ref_col} — join to get {ref_tbl.replace('DIM_','').replace('_',' ').title()} details")
                    break

        # Status-like columns — list the values
        for sc, svals in tbl_analysis["status_cols"]:
            if sc == cn and svals:
                note_parts.append(f"Values: {', '.join(svals)}")
                break

        # Date columns
        if _is_date(col):
            if "_DATE_ID" in cn.upper() or cn.upper().endswith("_ID") and _is_id_col(cn):
                note_parts.append("Date key — join to DIM_DATE on DATE_ID to get Full_Date, Month_Name, Year, Quarter")
            else:
                note_parts.append("Date column — use for time-series filtering and grouping")

        # Pct/ratio columns
        if any(kw in cn.upper() for kw in {"_PCT", "_RATIO", "_RATE", "MARGIN", "YIELD"}):
            note_parts.append("Stored as decimal (e.g. 0.75 = 75%) — multiply by 100 for percentage display")

        # Build meaning placeholder or concrete meaning
        meaning = _infer_meaning(cn, col, tbl_analysis, table)

        note_str = " | ".join(note_parts) if note_parts else ""

        # Flag columns we cannot interpret
        if meaning == "NEEDS_CONTEXT":
            meaning = f"[DESCRIBE: what does {cn} represent in your business?]"
            note_str = f"NEEDS CONTEXT — {note_str}" if note_str else "NEEDS CONTEXT — Please describe what this column means and how it should be used in queries"

        lines.append(f"| {cn} | {ctype} | {meaning} | {note_str} |")

    lines.append("")

    # FK join relationships for this table
    if tbl_analysis["joins"]:
        lines.append("**Join Relationships:**")
        lines.append("")
        for fk_col, ref_tbl, ref_col in tbl_analysis["joins"]:
            lines.append(f"- `{tname}.{fk_col}` -> `{ref_tbl}.{ref_col}`")
        lines.append("")

    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def _infer_meaning(col_name: str, col: ColumnInfo, tbl: dict, table: TableInfo) -> str:
    """
    Attempt to infer a concrete English meaning for a column from its name and type.
    Returns NEEDS_CONTEXT if we cannot make a confident inference.
    """
    cn  = col_name.upper()
    raw = col_name.replace("_", " ").replace("USD", "(USD)").replace("PCT", "(%)").strip()

    # Primary / foreign keys
    if col.is_primary_key:
        return f"Unique identifier for each {table.name.replace('FACT_','').replace('DIM_','').replace('_',' ').lower()} record"
    if col.is_foreign_key or _is_id_col(col_name):
        ref_tbl = col_name.replace("_ID", "").replace("_id", "")
        return f"Reference to {ref_tbl.replace('_',' ').title()} dimension table"

    # Common well-known column patterns
    known = {
        "FULL_NAME":           "Full display name — use this for name in query results",
        "FIRST_NAME":          "First (given) name",
        "LAST_NAME":           "Last (family) name",
        "STATUS":              "Record status — filter for active records",
        "CREATED_AT":          "Timestamp when record was created",
        "UPDATED_AT":          "Timestamp when record was last updated",
        "EMAIL":               "Email address",
        "PHONE":               "Phone number",
        "ADDRESS":             "Street address",
        "CITY":                "City",
        "STATE":               "State or province",
        "ZIP":                 "Postal/ZIP code",
        "COUNTRY":             "Country",
        "DESCRIPTION":         "Free-text description",
        "NOTES":               "Free-text notes",
        "IS_ACTIVE":           "Whether record is active (True/False)",
        "IS_DELETED":          "Soft-delete flag (True = deleted)",
        "CREATED_BY":          "User who created the record",
        "UPDATED_BY":          "User who last updated the record",
        "TOTAL_CHARGE_USD":    "Total amount billed (USD) — use SUM for revenue",
        "GROSS_PROFIT_USD":    "Revenue minus cost — use SUM for profit",
        "COGS_USD":            "Cost of goods sold — use SUM",
        "MARGIN_PCT":          "Profit margin (decimal) — use AVG, multiply by 100 for %",
        "INSURANCE_PAYMENT_USD": "Amount paid by insurance — use SUM",
        "PATIENT_PAYMENT_USD": "Amount paid by patient — use SUM",
        "COPAY_USD":           "Patient copay portion — use SUM",
        "FILL_STATUS":         "Prescription fill status — filter 'Dispensed' for completed",
        "BATCH_STATUS":        "Batch production status — filter 'Released' for approved",
        "YIELD_PCT":           "Production yield (decimal, e.g. 0.91 = 91%) — use AVG",
        "WASTE_PCT":           "Waste percentage (decimal) — use AVG",
        "TOTAL_BATCH_COST_USD":"Total cost to produce batch including labor and ingredients — use SUM",
        "LABOR_COST_USD":      "Staff labor cost — use SUM",
        "INGREDIENT_COST_USD": "Raw material cost — use SUM",
        "OVERHEAD_COST_USD":   "Overhead/indirect cost — use SUM",
        "TRANSACTION_AMOUNT_USD":"Transaction value — use SUM for volume",
        "OUTSTANDING_BALANCE_USD":"Unpaid loan balance — use SUM",
        "CLOSING_BALANCE_USD": "End-of-period account balance — use SUM",
        "AVERAGE_DAILY_BALANCE_USD":"Average balance over period — use AVG",
        "TOTAL_DEPOSITS_USD":  "Total deposit amount — use SUM",
        "TOTAL_WITHDRAWALS_USD":"Total withdrawal amount — use SUM",
        "DAYS_PAST_DUE":       "Number of days payment is overdue — use MAX or AVG",
        "CREDIT_SCORE":        "Customer credit score — use AVG",
        "FORMULA_NAME":        "Name of the compounded medication formula — use as medication name in results",
        "PAYER_NAME":          "Insurance or payment source name — use as insurer name in results",
        "SUPPLIER_NAME":       "Supplier company name — use as vendor name in results",
        "EQUIPMENT_NAME":      "Equipment device name — use as machine name in results",
        "BRANCH_NAME":         "Bank branch name",
        "PRODUCT_NAME":        "Product name",
        "CHANNEL_NAME":        "Channel through which transaction or order occurred",
    }

    if cn in known:
        return known[cn]

    # Pattern-based inference
    if cn.endswith("_USD"):
        return f"{raw.replace(' Usd','').strip()} amount in US dollars — use SUM"
    if cn.endswith("_PCT"):
        return f"{raw.replace(' Pct','').strip()} percentage (stored as decimal 0-1) — use AVG, multiply by 100"
    if cn.endswith("_DATE") or cn.endswith("_AT"):
        return f"Date/timestamp of {raw.replace(' Date','').replace(' At','').strip().lower()}"
    if cn.endswith("_DATE_ID") or (cn.endswith("_ID") and "DATE" in cn):
        return f"Date key — join to DIM_DATE on DATE_ID"
    if cn.endswith("_COUNT") or cn.startswith("NUM_") or cn.startswith("NUMBER_OF_"):
        return f"Count of {raw.replace(' Count','').replace('Num ','').strip().lower()} — use SUM"
    if cn.endswith("_NAME") and not _is_id_col(col_name):
        entity = cn.replace("_NAME", "").replace("_", " ").title()
        return f"Display name of the {entity.lower()}"
    if cn.startswith("IS_") or cn.startswith("HAS_"):
        attr = cn.replace("IS_","").replace("HAS_","").replace("_"," ").lower()
        return f"Boolean flag — whether record {attr}"
    if cn.startswith("TOTAL_") and _is_numeric(col):
        return f"Total {raw.replace('Total ','').lower()} — use SUM"
    if cn.startswith("AVG_") and _is_numeric(col):
        return f"Average {raw.replace('Avg ','').lower()} — use AVG"

    # Cannot infer confidently
    return "NEEDS_CONTEXT"


# ---------------------------------------------------------------------------
# System prompt — minimal, focused
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a data documentation writer.

Your job is to complete a pre-filled knowledge base template.

RULES:
1. Replace every [Write ...] and [DESCRIBE ...] placeholder with a clear English sentence.
2. Do NOT change any column names, table names, SQL expressions, or metric lines — they are pre-filled and correct.
3. For any column that still shows NEEDS CONTEXT in its Notes — leave that text as-is so the user knows to fill it in.
4. Add any additional key metrics you can identify from numeric columns not already listed.
5. Complete the Business Vocabulary table with terms from the columns you can see.
6. Output ONLY the completed markdown. No preamble, no explanation."""


# ---------------------------------------------------------------------------
# Main prompt builder
# ---------------------------------------------------------------------------

def _build_column_registry(schema: SchemaContext) -> str:
    lines = []
    for table in schema.tables:
        col_names = [c.name for c in table.columns]
        lines.append(f"{table.name}: {', '.join(col_names)}")
    return "\n".join(lines)


def _build_prompt(schema: SchemaContext, domain: str, source_id: str) -> str:
    domain_context = get_domain_context(domain)
    table_names    = ", ".join(t.name for t in schema.tables)
    generated_at   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    registry       = _build_column_registry(schema)
    analysis       = _analyze_schema(schema)

    # Pre-fill all table blocks in Python
    table_blocks = ""
    for table in schema.tables:
        table_blocks += _build_table_block(table, analysis[table.name], schema)

    # Pre-build join relationships section
    all_joins = []
    for table in schema.tables:
        for fk_col, ref_tbl, ref_col in analysis[table.name]["joins"]:
            all_joins.append(f"| {table.name} | {fk_col} | {ref_tbl} | {ref_col} |")
    join_table = "\n".join(all_joins) if all_joins else "| [No FK relationships detected — add manually if needed] | | | |"

    # Pre-build vocabulary starters from DIM name columns
    vocab_starters = _build_vocab_starters(schema, analysis)

    return f"""Complete the following pre-filled knowledge base document.

DOMAIN: {domain}
DOMAIN CONTEXT (for understanding business meaning only — all column/table names are already filled in):
{domain_context}

AUTHORITATIVE COLUMN REGISTRY (every valid name is already used in the sections below):
{registry}

---START OF DOCUMENT---

# DataPilot Knowledge Base

> **Source:** {source_id}
> **Domain:** {domain}
> **Generated:** {generated_at}
> **Tables:** {table_names}

---

{table_blocks}

## Business Vocabulary

| Term | Plain English Meaning | SQL Expression | Tables Needed | Filters to Apply |
|------|----------------------|----------------|---------------|-----------------|
{vocab_starters}
[Add more rows for any additional business terms not listed above]

---

## Join Relationships

| From Table | Join Column | To Table | Join Column |
|-----------|-------------|----------|-------------|
{join_table}

---

*Edit this file to fill in NEEDS CONTEXT columns. After saving, the AI will follow your definitions when generating SQL.*

---END OF DOCUMENT---"""


def _build_vocab_starters(schema: SchemaContext, analysis: dict) -> str:
    """
    Pre-build Business Vocabulary rows from what Python can determine
    from the schema — numeric columns in fact tables become metric rows,
    DIM name columns become entity rows.
    """
    rows = []

    for table in schema.tables:
        tbl = analysis[table.name]
        tname = table.name

        if tbl["is_fact"]:
            # Status filter for completed records
            status_col = None
            status_val = None
            for sc, sv in tbl["status_cols"]:
                good = [v for v in sv if v.lower() in
                        {"dispensed","released","settled","completed","active",
                         "delivered","paid","approved","success"}]
                if good:
                    status_col = sc
                    status_val = good[0]
                    break

            filt_str = f"`{status_col} = '{status_val}'`" if status_col else "``"

            for m in tbl["key_metrics"]:
                if "COUNT" in m["sql"]:
                    term = tname.replace("FACT_","").replace("_"," ").lower() + " count"
                else:
                    col_in_sql = re.search(r'\((\w+)\)', m["sql"])
                    if col_in_sql:
                        col_part = col_in_sql.group(1)
                        term = col_part.replace("_", " ").replace("USD","").replace("PCT","").strip().lower()
                    else:
                        term = m["label"].lower()

                rows.append(
                    f"| {term} | {m['label']} | `{m['sql']}` | {tname} | {filt_str} |"
                )

        elif tbl["is_dim"]:
            # Entity label rows
            for col in table.columns:
                cn = col.name.upper()
                if cn == "FULL_NAME" or cn.endswith("_NAME") and not _is_id_col(col.name):
                    entity = tname.replace("DIM_","").replace("_"," ").lower()
                    rows.append(
                        f"| {entity} name | Display name of {entity} | `{col.name}` | {tname} | `STATUS = 'Active'` |"
                    )
                    break

    return "\n".join(rows[:30])  # Cap at 30 rows to keep tokens manageable


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

async def generate_knowledge_base(
    schema: SchemaContext,
    domain: str,
    source_id: str,
    model_manager: ModelManager,
) -> str:
    logger.info(
        "Generating KB | source=%s | domain=%s | tables=%d",
        source_id, domain, len(schema.tables),
    )

    # If the schema is large, generate section-by-section to avoid token limits
    if len(schema.tables) > 6:
        return await _generate_chunked(schema, domain, source_id, model_manager)

    prompt = _build_prompt(schema, domain, source_id)
    raw    = await model_manager.generate_markdown(
        user_prompt   = prompt,
        system_prompt = _SYSTEM_PROMPT,
    )
    md = _extract_markdown(raw)
    if not md.strip():
        raise RuntimeError(
            "Interview model returned an empty response. "
            "Check the model is pulled and num_predict is high enough."
        )
    logger.info("KB generated: %d chars | source=%s", len(md), source_id)
    return md


async def _generate_chunked(
    schema: SchemaContext, domain: str, source_id: str,
    model_manager: ModelManager,
) -> str:
    """
    For large schemas (7+ tables), generate the KB in two passes:
      Pass 1: Table sections only (Python pre-fills all structure, Llama fills descriptions)
      Pass 2: Business vocabulary and join relationships (from Python analysis)
    Then combine into one clean markdown document.
    """
    logger.info("Large schema (%d tables) — using chunked generation", len(schema.tables))

    domain_context = get_domain_context(domain)
    table_names    = ", ".join(t.name for t in schema.tables)
    generated_at   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    registry       = _build_column_registry(schema)
    analysis       = _analyze_schema(schema)

    # Split tables into chunks of 4
    chunks = [schema.tables[i:i+4] for i in range(0, len(schema.tables), 4)]
    all_table_sections = []

    for chunk_idx, chunk_tables in enumerate(chunks):
        table_blocks = ""
        for table in chunk_tables:
            table_blocks += _build_table_block(table, analysis[table.name], schema)

        chunk_prompt = f"""Complete the description placeholders in these pre-filled table sections.
Replace every [Write ...] and [DESCRIBE ...] with a clear English sentence.
Do NOT change any column names, SQL, or metric lines.
Leave NEEDS CONTEXT tags exactly as-is.

DOMAIN: {domain}
DOMAIN CONTEXT: {domain_context[:1000]}

COLUMN REGISTRY:
{registry}

---
{table_blocks}
---

Output ONLY the completed table sections with no other text."""

        raw = await model_manager.generate_markdown(
            user_prompt   = chunk_prompt,
            system_prompt = _SYSTEM_PROMPT,
        )
        raw = raw.strip()
        # Strip any markers the model added
        for marker in ["---START OF DOCUMENT---", "---END OF DOCUMENT---",
                       "# DataPilot Knowledge Base"]:
            raw = raw.replace(marker, "").strip()
        all_table_sections.append(raw)
        logger.info("Chunk %d/%d complete", chunk_idx+1, len(chunks))

    # Build vocab and joins entirely from Python analysis — no LLM needed
    vocab_rows = _build_vocab_starters(schema, analysis)
    all_joins = []
    for table in schema.tables:
        for fk_col, ref_tbl, ref_col in analysis[table.name]["joins"]:
            all_joins.append(f"| {table.name} | {fk_col} | {ref_tbl} | {ref_col} |")
    join_section = "\n".join(all_joins) if all_joins else "| [No FK relationships detected] | | | |"

    # Assemble final document
    final_md = f"""# DataPilot Knowledge Base

> **Source:** {source_id}
> **Domain:** {domain}
> **Generated:** {generated_at}
> **Tables:** {table_names}

---

{chr(10).join(all_table_sections)}

## Business Vocabulary

| Term | Plain English Meaning | SQL Expression | Tables Needed | Filters to Apply |
|------|----------------------|----------------|---------------|-----------------|
{vocab_rows}

---

## Join Relationships

| From Table | Join Column | To Table | Join Column |
|-----------|-------------|----------|-------------|
{join_section}

---

*Edit this file to fill in NEEDS CONTEXT columns. After saving, the AI will follow your definitions when generating SQL.*"""

    logger.info("Chunked KB assembled: %d chars | source=%s", len(final_md), source_id)
    return final_md


def _extract_markdown(raw: str) -> str:
    start_marker = "---START OF DOCUMENT---"
    end_marker   = "---END OF DOCUMENT---"
    if start_marker in raw and end_marker in raw:
        start = raw.index(start_marker) + len(start_marker)
        end   = raw.index(end_marker)
        return raw[start:end].strip()
    if "# DataPilot Knowledge Base" in raw:
        idx = raw.index("# DataPilot Knowledge Base")
        return raw[idx:].strip()
    return raw.strip()
