# Local release procedure

1. Confirm the author has approved the final release and the anonymous repository destination.
2. Use an isolated checkout of `b240974853719fe3a8b4e03863081898f3ce6ab0`. Review the complete binary-capable patch and publication inventory provided with the release materials. Alternatively, stage files from the release ZIP against this checkout.
3. Verify `RELEASE_SHA256SUMS.txt` and inspect the patch. The original core model and frozen artifacts should show zero changes. Open `REBUTTAL.md` and the experiment index and check relative links.
4. Run the stored-statistic verification and tests if a fresh publication check is desired. Review anonymous author and committer metadata before any commit. Keep the release archive, local audit logs, writing materials and any private author response outside the published repository.
5. Push and refresh the anonymous mirror only after explicit author authorization. Verify the resulting anonymous view and published file hashes.

The supplementary branch and archive are prepared locally. No publication operations are performed by this procedure itself.

