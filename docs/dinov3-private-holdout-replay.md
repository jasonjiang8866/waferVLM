# Private replay of the DINOv3 size holdout

The size study can retain its accepted worker archive for offline analysis. Before a separately authorized run, set the repository variable `DINO_HOLDOUT_RECIPIENT_CERT` to the recipient's PEM-encoded RSA public certificate. Keep the corresponding private key with the recipient. The workflow tests encryption before GPU allocation. With the variable unset, only the existing aggregate receipt is retained. The completed November size study used aggregate-only retention.

After a successful run, download the encrypted artifact and the ordinary study receipts before their 90-day expiry. On the recipient's machine, use a private directory outside the checkout, with the following files in it. Run the Python command from the checkout with the package installed. Replace `/private/run` with that directory.

```sh
umask 077
openssl cms -decrypt -binary -inform DER -in /private/run/holdout.cms \
  -recip /private/run/recipient.pem -inkey /private/run/recipient.key \
  -out /private/run/experiment.tar.gz
python -m analysis.dinov3_size_private /private/run/experiment.tar.gz \
  /private/run/launch-spec.json /private/run/acceptance.json /private/run/diagnostics.json
```

Replay checks the archive SHA-256 against the original receipt, then repeats acceptance against the frozen manifest and all twelve endpoint identities. The archive contains the original eight probabilities per map. The local report includes true-row/predicted-column confusion matrices, per-class recall, and the four paired outcomes for every true `loc` map by seed and adaptation method. A Base rescue means Small missed the defect and Base predicted it correctly.

Timing sums the synchronized batch durations amortized over their maps. End-to-end includes decoding and device transfer. Forward includes the probability transfer. Both exclude model loading. Peak memory is the maximum PyTorch CUDA allocation in bytes during prediction, including the resident model. Older exports without a memory measurement produce JSON `null`. Keep the decrypted archive and the diagnostic report local.
