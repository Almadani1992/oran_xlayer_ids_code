# Radio-evidenced attribution and label-free screening of uplink attacks in 5G Open RAN

Code, derived labels and result files for the paper
"Which UE Sent the Attack? Radio-Evidenced Attribution and Label-Free Screening of Uplink Attacks in 5G Open RAN"
(A. M. Al-madani and X. Ying, Hunan University).

The repository contains:

* a streaming GTP-U decapsulator (`code/agg.c`) that turns 5G core packet captures into per-second, per-tunnel features without storing the captures;
* per-UE, per-second attack labels for the 16 NetsLab-5GORAN-IDD sessions whose captures and radio logs overlap in time (`data/netslab_per_ue_second_labels.csv`);
* the cross-NAT attribution ranker and the label-free self-envelope screening score;
* scripts that regenerate every table and figure of the paper.

## Data

Both datasets are public (CC BY 4.0) and are not redistributed here.

| Dataset | Source | Used for |
|---|---|---|
| NetsLab-5GORAN-IDD | Zenodo record 18923275 (also Kaggle, doi:10.34740/kaggle/ds/7416931) | audit, detection, attribution |
| NCSRD-DS-5GDDoS v3 | Zenodo record 13900057 | label-free screening |

Place the files as follows:

```
raw/netslab/Lower_Layer_Data.db
raw/netslab/Network_Dataset.csv
raw/netslab/lower/<Zip>__<file>.txt        # radio logs extracted from the five zip archives
raw/ncsrd/amari_ue_data_merged_with_attack_number.csv
raw/ncsrd/summary_report.xlsx
```

The packet captures do not need to be downloaded: `code/run_one.sh` streams each capture member directly from the Zenodo archive with HTTP range requests.

## Pipeline

Run all commands from the repository root.

```bash
pip install -r requirements.txt
gcc -O3 -march=native -o code/agg code/agg.c

# Evidence reconstruction: per-second tunnel features for all 41 captures (about 16 GB is streamed; 6 parallel jobs)
cat work/jobs.txt | xargs -P 6 -L 1 code/run_one.sh
python3 code/radio_parse.py          # radio logs -> work/radio.parquet
python3 code/build_joint.py          # tunnel <-> UE matching -> work/ue_map.csv
python3 code/joint.py                # per-UE, per-second joint table and victim-bound labels

# Detection with corrected labels (Table III)
python3 code/exp1b.py

# Cross-NAT attribution (Table IV, Figs. 5 and 7b)
python3 code/exp4_attr.py 30 15
python3 code/exp4_attr.py 60 30
python3 code/fig_analysis.py         # feature importance (Fig. 7a)

# Label-free screening on NCSRD (Table V, Figs. 6 and 7c)
python3 code/ncsrd_prepare.py        # labels
python3 code/ncsrd_exp.py            # features
python3 code/ncsrd_exp2.py           # supervised splits
python3 code/ncsrd_unsup.py          # label-free score

# Figures and tables
python3 code/fig_audit.py; python3 code/fig_confound.py; python3 code/fig_tunnel.py
python3 code/fig_attr.py; python3 code/fig_ncsrd.py; python3 code/fig_analysis_plot.py
python3 code/make_tables.py
```

`work/` already contains the per-second tunnel features (`work/net/`), the tunnel-UE mapping and all result files, so the figures and tables can be rebuilt without repeating the experiments.

## Label file

`data/netslab_per_ue_second_labels.csv` has one row per UE and second:

| column | meaning |
|---|---|
| session | NetsLab capture/radio session |
| ue_id | UE identifier in the O-DU radio log |
| unix_second | time (s) |
| tunnel_inner_ip | inner address of the GTP-U tunnel matched to the UE |
| attack | 1 if the UE sent at least one packet to the victim (192.168.0.10) in that second |
| victim_pkts, victim_bytes | uplink packets and bytes to the victim |
| ul_pkts, ul_bytes | all inner uplink packets and bytes of the tunnel |

## License

Code: MIT. Derived data follow the CC BY 4.0 licences of the source datasets; please cite them.
