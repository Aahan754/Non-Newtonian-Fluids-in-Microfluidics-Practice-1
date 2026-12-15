# COMSOL spatial export fixture

`H2O_100x096.txt` is the user-provided COMSOL 6.0 export used to validate
`data_tools.comsol.load_comsol_table`. The source metadata reports a 2D model,
3116 nodes, and length unit `mm`. The single exported field is named `u (m/s)`;
the adapter intentionally does not infer whether `u` is a velocity magnitude
or a component. Coordinate rows are mesh-node samples; element connectivity
is not present in this export.
