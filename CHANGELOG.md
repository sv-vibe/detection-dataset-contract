# CHANGELOG

<!-- version list -->

## v1.1.1 (2026-12-25)

### Documentation

- Add English, Russian and Latvian user guides
  ([#16](https://github.com/sv-vibe/detection-dataset-contract/pull/16),
  [`2e9ab83`](https://github.com/sv-vibe/detection-dataset-contract/commit/2e9ab8311e60913a64785e8cfcd013b8fa7e01da))

### Performance Improvements

- **validation**: Speed up numeric row and annotation checks
  ([#17](https://github.com/sv-vibe/detection-dataset-contract/pull/17),
  [`4d20cac`](https://github.com/sv-vibe/detection-dataset-contract/commit/4d20cac69f05d26ba1fd0c414c1e27cedf69a92d))


## v1.1.0 (2026-12-17)

### Features

- Centralize detection dataset validation in Pandera
  ([#14](https://github.com/sv-vibe/detection-dataset-contract/pull/14),
  [`91df7ae`](https://github.com/sv-vibe/detection-dataset-contract/commit/91df7ae8796fb31d13c56fb7a4aad61cd7be6405))

### Testing

- Pin literal label identity across overlapping annotations
  ([#13](https://github.com/sv-vibe/detection-dataset-contract/pull/13),
  [`6676657`](https://github.com/sv-vibe/detection-dataset-contract/commit/6676657db70ca74752607e4d13b079e46d7d7d6b))


## v1.0.3 (2026-12-11)

### Bug Fixes

- Expose inline types to installed wheel consumers
  ([#12](https://github.com/sv-vibe/detection-dataset-contract/pull/12),
  [`45216bd`](https://github.com/sv-vibe/detection-dataset-contract/commit/45216bd832f9655e315f50d65c337d48ad748f73))

### Build System

- Add prek hooks for file checks, commit subjects and tests
  ([#8](https://github.com/sv-vibe/detection-dataset-contract/pull/8),
  [`bde7bb0`](https://github.com/sv-vibe/detection-dataset-contract/commit/bde7bb0145a58e7b8b4a13be44bcf5e32653369f))

### Documentation

- Record current feature decisions and supersede earlier plans
  ([#11](https://github.com/sv-vibe/detection-dataset-contract/pull/11),
  [`7f8a872`](https://github.com/sv-vibe/detection-dataset-contract/commit/7f8a872bc0f3135279bf7326cf6f5b86c2a9083d))


## v1.0.2 (2026-12-05)

### Bug Fixes

- Name the schema_version field in a docstring
  ([#7](https://github.com/sv-vibe/detection-dataset-contract/pull/7),
  [`47c14b6`](https://github.com/sv-vibe/detection-dataset-contract/commit/47c14b664e16e4169c7119d2f29f41c8888a0337))

### Continuous Integration

- Add automated release and dependabot
  ([#5](https://github.com/sv-vibe/detection-dataset-contract/pull/5),
  [`17348d1`](https://github.com/sv-vibe/detection-dataset-contract/commit/17348d1a19f20a24b0b2319d0d4779ecb5f60019))


## v1.0.1 (2026-12-04)

### Build System

- Describe and license the package for PyPI as 1.0.1
  ([`2ba06bc`](https://github.com/sv-vibe/detection-dataset-contract/commit/2ba06bc7cee18b7e4cb9e823e3c0a99c1422fef3))

### Continuous Integration

- Upload each version tag to PyPI
  ([`99004d5`](https://github.com/sv-vibe/detection-dataset-contract/commit/99004d55f1cce9563d15ce3b03d35cf7e0c7f61d))

### Documentation

- Point README install URL at sv-vibe/detection-dataset-contract
  ([`0e43bb1`](https://github.com/sv-vibe/detection-dataset-contract/commit/0e43bb1cd70e80386ae0463f29478983090b3363))


## v1.0.0 (2026-11-29)

### Features

- Define the published detection dataset v1 contract
  ([`3078868`](https://github.com/sv-vibe/detection-dataset-contract/commit/30788687f3f84498e4e6766646c8bcde373fecb5))

### Testing

- Bind fixture dimensions for each corpus case
  ([`b4a3c13`](https://github.com/sv-vibe/detection-dataset-contract/commit/b4a3c1304294b8baddd4bc27f5fd9535a57778ca))
