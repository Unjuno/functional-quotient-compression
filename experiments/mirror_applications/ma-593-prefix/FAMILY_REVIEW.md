# MA-590 and MA-593

Fact. Both prompt compression gates failed. MA-590 trained separable layer KV factors and missed private prefix accuracy. MA-593 learned input shifts independently before compressing. With two shifts per bucket, orthogonal unbinding leaves exactly one rotated interfering shift. Summed over paired tasks its squared norm equals total signal energy, explaining NMSE one. The common right Hadamard factor cancels between binding and unbinding, explaining identical MAP and Hadamard results.

Interpretation. The losses have different causes. MA-590 suggests a restrictive parameterization or fitting difficulty. MA-593 has unavoidable cross-talk with this decoder.

Redesign. MA-595 uses separately addressable rows. Hold the prompt and internal adapter bases and initialization scheme fixed when comparing shared versus independent task codes. Include prompt-only and adapter-only controls.
