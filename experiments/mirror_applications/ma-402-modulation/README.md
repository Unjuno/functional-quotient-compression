# MA-402 | Selective FiLM extensions

PA63 motivates feature-wise scale and bias. Compare diagonal regression, residual-only neighbor mixing, their joint fit, dense affine regression and rank-one residuals. Select at most eight conditions by held-out validation gain before sampling the test features. Jointly refit diagonal coefficients are used at selected IDs. Rank one approximates the dense correction to the original diagonal fit at identical IDs.

Run python source/bench.py development then fresh with single-threaded NumPy. The fit time covers the entire comparison bank, with no iterative optimization. Deployment bytes cover one method including the selected ID list in the header. Timed inference includes gather and scatter. Multiply counts omit indexing and additions.
