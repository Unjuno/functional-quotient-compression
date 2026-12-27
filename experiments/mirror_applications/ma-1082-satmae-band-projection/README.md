# MA-1082 · SatMAE band projection sharing

[PA344](https://arxiv.org/abs/2207.08051) already assigns separate convolutions and channel encodings to multispectral groups. The additional freedom here is a four-dimensional orthogonal input transformation relating the two equal-width groups. A separate two-channel SWIR projection remains fully paid.

[Protocol](PROTOCOL.json) · [Status](STATUS.md)

[Upstream](https://github.com/sustainlab-group/SatMAE/tree/0b210aceb37a14bbbd897110db5b104b3271d818) specifies 12 attention heads in its Base factory. The [MVRL mirror](https://huggingface.co/MVRL/satmae-vitbase-multispec-pretrain/tree/0890e457fc6ed7b88671c985dcf5c2498a3d6ce2) specifies 16. The weights alone cannot determine attention partitioning. The experiment fixes 12 as primary and reports the native 16-head result separately.
