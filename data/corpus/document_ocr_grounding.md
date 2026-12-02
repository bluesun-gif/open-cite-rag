# Document OCR & Grounding Verification Pipeline

## Multi-Format Ingestion & Queueing
Supported ingestion formats include digital PDF, scanned PDF, JPG, PNG, multi-frame TIFF, XLSX, XLS, and CSV. Spreadsheets must be parsed with cached cell values only (`data_only=True`) and XML bomb protection (`defusedxml`), never executing macros or recalculating untrusted formulas. Uploads over 50 MB are rejected before worker dispatch, and PDFs with 12 or more pages fan out across Celery page-chunk workers.

## Mandatory Grounding Gate
Every extracted scalar field (invoice number, date, supplier, customer, subtotal, tax, total, currency) must match a whole-token span in the parsed page words or spreadsheet cell reference. Substring digit matches inside company registration codes or tax percentages (such as matching `6` inside `65351-M` or `6%`) are explicitly forbidden. Any LLM proposal that fails grounding is forced to `null` with an `UNGROUNDED_FIELD` validation issue.

## Smart LLM Cascade
Deterministic rules process clean digital invoices offline at zero API cost. The LLM extractor is invoked only when rules leave a required field empty, fail arithmetic validation (`subtotal + tax != total`), or report mean OCR confidence below 0.86.
