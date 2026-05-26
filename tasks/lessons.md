# Lessons Learned

Retrospective entries appended after each task. Read this at session start.

---

## [2026-05-23] Task 1: CKA Module Implementation
**What was done:** Implemented linear CKA module with normalized Gram matrices and full test coverage.
**Mistakes / gotchas:** 
- Initial implementation used unnormalized Gram matrices, which failed the linear-transform-invariance test
- Discovered that normalized Gram matrices (division by Frobenius norm) achieve invariance to invertible linear transforms, making test pass
- Required adding tests/__init__.py for pytest to discover the test module correctly
**Improvement for next time:** When implementing CKA-like similarity metrics, remember that normalization of kernel/Gram matrices is key to achieving invariance properties. Test-driven approach helped identify the correct mathematical formulation.

## [2026-05-26] Repo cleanup: remove web app, keep ML/interpretability code
**What was done:** Deleted backend/, frontend/, tasks/, venv/; updated .gitignore and requirements.txt; created README.md.
**Mistakes / gotchas:**
- `.venv` had peft/accelerate missing even though requirements.txt listed them — the venv was partially stale, needed `pip install peft accelerate` to restore
**Improvement for next time:** After trimming requirements.txt, always verify the local venv actually has all listed packages installed before marking verification as done.
