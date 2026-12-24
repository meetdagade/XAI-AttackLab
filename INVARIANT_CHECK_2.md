# Additional relation screen

Minimum pass percentages across splits, train / validation. The screen requires at least 99.9% in each training partition before applying the same threshold to each validation partition. Rates for training failures are diagnostic. These rules never modify primary feasibility. Shortest and longest refer to flow packets. IP bounds use IP packet lengths. Flow duration uses FLOW_DURATION_MILLISECONDS.

|Relation|UNSW|CIC|ToN|Train screen|Admit|
|---|---|---|---|---|---|
|IN bytes >= packets|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|IN bytes >= packets * shortest|98.4678283% / 98.3779351%|100.0000000% / 100.0000000%|99.5882780% / 97.1891670%|False|False|
|IN bytes <= packets * longest|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|IN bytes >= packets * min IP|98.4678283% / 98.3779351%|100.0000000% / 100.0000000%|99.5882780% / 97.1891670%|False|False|
|IN bytes <= packets * max IP|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|IN duration <= flow|100.0000000% / 100.0000000%|99.9868418% / 99.9639073%|100.0000000% / 100.0000000%|True|True|
|IN zero packet implies zero bytes|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|OUT bytes >= packets|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|OUT bytes >= packets * shortest|99.9921377% / 99.9969624%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|OUT bytes <= packets * longest|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|OUT bytes >= packets * min IP|99.9921377% / 99.9969624%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|OUT bytes <= packets * max IP|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|OUT duration <= flow|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|
|OUT zero packet implies zero bytes|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|100.0000000% / 100.0000000%|True|True|

Exact counts per split are in local data/build1/extended.json. Comparisons use integer counts before rounding.
