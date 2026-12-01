# Privacy Notice (Draft Placeholder)

> **IMPORTANT NOTICE FOR COUNSEL**:
> This document is a placeholder framework outlining technical data processing
> and retention mechanisms for the SpectraGuard Deepfake Detection service.
> It DOES NOT constitute legal advice. A qualified attorney must review,
> amend, and approve the final text before public deployment to ensure full
> compliance with applicable laws (e.g., GDPR, CCPA/CPRA, Illinois BIPA, Texas CUBI).

---

## 1. Information We Collect

### A. Uploaded Media
- Images submitted for deepfake and AI-generation analysis.
- **Default Retention Policy**: Uploaded images are held strictly in temporary memory during analysis and are **discarded immediately** upon response delivery unless the user or API client explicitly opts into retained storage (`retain_uploads_default = true`).

### B. Technical Diagnostic Data & Provenance
For every submitted request, we persist minimal technical metadata required for auditability, model monitoring, and provenance tracking:
- Cryptographic hash (SHA-256) of the uploaded image.
- Image dimensions (width, height) and byte size.
- Detected face bounding box coordinates (if any).
- Classification scores, probabilities, and model version identifiers.
- Timestamp of analysis and performance metrics (processing latency).

---

## 2. Retention Periods

- **Analysis Metadata**: Retained for a maximum of **30 days** by default (configurable via `METADATA_RETENTION_DAYS`), after which records are permanently purged by an automated retention job.
- **Audit Logs**: Immutable event logs (recording data creation, access, and deletion events) are maintained to fulfill security compliance obligations.

---

## 3. User Rights: Access and Deletion

- **Access & Scoped History**: Authenticated users can review their historical analysis records via `/api/v1/analyses`. Users can access only their own records.
- **Right to Erasure (Deletion)**: Users may request immediate deletion of any analysis record via `DELETE /api/v1/analyses/{id}`. Deleting a record irreversibly removes associated artifact files from object storage before purging the database row.

---

## 4. Contact Information & Data Controller

*[Insert Organization Legal Name, Registered Address, and Data Protection Officer Contact Details]*
