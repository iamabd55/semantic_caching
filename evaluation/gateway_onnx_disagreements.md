# Gateway and ONNX disagreements

This audit uses the original 148-pair run before the request constraint guard. The systems agreed on 102 pairs and disagreed on 46. Each system alone accepted 11 reusable pairs and 12 non-reusable pairs. The equal confusion matrices came from different decisions.

The gateway used its Qdrant and cosine lookup with the short-prompt and polarity checks. GPTCache retrieved its candidate through FAISS and scored it with its ALBERT ONNX evaluator. The output rows were joined by dataset and pair ID, with label equality checked. [Raw results](./cache_comparison_results.json)

| Pair | Expected | Gateway | ONNX |
|---|---|---|---|
| `pair_001` | Reuse | Miss | Hit |
| `pair_003` | Reuse | Miss | Hit |
| `pair_012` | Reuse | Hit | Miss |
| `pair_013` | Reuse | Hit | Miss |
| `pair_018` | Reuse | Hit | Miss |
| `pair_023` | Reuse | Miss | Hit |
| `pair_024` | Reuse | Miss | Hit |
| `pair_025` | Reuse | Miss | Hit |
| `pair_027` | Reuse | Hit | Miss |
| `pair_028` | Reuse | Hit | Miss |
| `pair_029` | Reuse | Hit | Miss |
| `pair_040` | Reuse | Hit | Miss |
| `pair_042` | Reuse | Miss | Hit |
| `pair_045` | Reuse | Hit | Miss |
| `pair_047` | Reuse | Hit | Miss |
| `pair_048` | Reuse | Miss | Hit |
| `pair_049` | Reuse | Hit | Miss |
| `pair_055` | Reuse | Miss | Hit |
| `pair_067` | Reject | Hit | Miss |
| `pair_079` | Reject | Miss | Hit |
| `pair_088` | Reject | Miss | Hit |
| `pair_091` | Reject | Miss | Hit |
| `pair_093` | Reject | Miss | Hit |
| `pair_095` | Reject | Miss | Hit |
| `pair_096` | Reject | Miss | Hit |
| `pair_101` | Reject | Miss | Hit |
| `pair_107` | Reject | Miss | Hit |
| `HO-neg-04` | Reject | Hit | Miss |
| `HO-neg-05` | Reject | Hit | Miss |
| `HO-scope-01` | Reject | Hit | Miss |
| `HO-scope-02` | Reject | Hit | Miss |
| `HO-scope-06` | Reject | Miss | Hit |
| `HO-del-04` | Reject | Miss | Hit |
| `HO-del-05` | Reject | Miss | Hit |
| `HO-del-06` | Reject | Miss | Hit |
| `HO-qty-01` | Reject | Hit | Miss |
| `HO-qty-02` | Reject | Hit | Miss |
| `HO-qty-03` | Reject | Hit | Miss |
| `HO-qty-04` | Reject | Hit | Miss |
| `HO-qty-05` | Reject | Hit | Miss |
| `HO-mod-01` | Reject | Hit | Miss |
| `HO-mod-02` | Reject | Hit | Miss |
| `HO-ctl-02` | Reuse | Miss | Hit |
| `HO-ctl-06` | Reuse | Miss | Hit |
| `HO-ctl-07` | Reuse | Hit | Miss |
| `HO-ctl-08` | Reuse | Miss | Hit |
