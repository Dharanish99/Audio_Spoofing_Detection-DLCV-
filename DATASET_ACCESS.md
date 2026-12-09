# ASVspoof 2019 LA data access

The benchmark is not included in this repository. Obtain it directly through the [ASVspoof 2019 organizers](https://www.asvspoof.org/index2019.html) and follow their registration and usage terms. The organizers' challenge page describes registration and delivery of train/development access; the database page points to its license page. Do not place unlicensed copies or third-party mirrors in this project.

For a prototype before ASVspoof access, `backend/prepare_mlaad_subset.py` downloads a small curated subset from [MLAAD-tiny on Hugging Face](https://huggingface.co/datasets/mueller91/MLAAD-tiny). The repository states CC BY-NC 4.0 for spoof files; bona-fide M-AILABS files retain the included M-AILABS license. This is suitable only for non-commercial academic use and is not a replacement for the project's stated ASVspoof benchmark.

After access is authorized, extract the Logical Access package to `data/ASVspoof2019_LA/` using the layout in `README.md`. Keep the official train, development and evaluation splits intact. Store the original license/access terms with your dataset records, not in a public repository. This code does not download or redistribute audio.

The interface does not store uploaded files. The training script does write derived checkpoints and development scores. Restrict local access to those artifacts and delete them when required by the data terms.

