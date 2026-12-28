# MA-1005

H (hypothesis) Conditioning on reference length reduces force MAE by 10% against frozen and fixed corrections without violating .001 eV/atom short-run drift.

T (fact) Seeds 100501–03. Cu Ag Al adaptation, Ni Pd Pt held. Eight configurations per element. Nine 20-step NVE trajectories per arm. Checkpoint 32,581,838 bytes. Errors in eV/atom and eV/angstrom. Peak drift in eV/atom.

|method|extra bytes|energy|force|peak drift|atoms/s|
|---|---:|---:|---:|---:|---:|
|frozen|128|.05667|1.21351|8.48e-6|56.61|
|fixed|224|.05002|1.10169|1.43e-5|57.06|
|sparse|164|.04890|1.06028|1.44e-5|58.92|
|scale|136|.05429|1.18546|1.26e-5|57.21|
|Mirror|272|.05171|1.14367|1.67e-5|55.61|

D (interpretation) FAIL. Mirror improves on frozen by 5.8% but loses to fixed and sparse. All pass the short drift screen. Sparse refit has the lowest mean errors with fewer bytes than both dense corrections.

C (hypothesis) Bulk reference distances can be poor descriptors for undercoordinated clusters. Agreement with EMT measures a transfer task and cannot establish real material accuracy.

U (unknown) Longer trajectories, DFT labels, foundation pretraining overlap, other checkpoints and larger periodic systems.
