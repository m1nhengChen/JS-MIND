# JS-MIND

Code for "Morphometric Network Alterations in Alzheimer's and Lewy Body Dementia: A Jensen-Shannon Divergence Based Similarity Network Approach" (*Alzheimer's & Dementia*, 2026). [[Paper]](https://doi.org/10.1002/alz71966_001529)

## Usage

```bash
pip install -r requirements.txt

# build networks from {subject}_lh.vtk / {subject}_rh.vtk
cd network_construction
./batch_jsmsn_from_vtk.sh /path/to/vtk_dir /path/to/output_dir

# example analysis; labels.csv has columns subject_id, label
python ../examples/example_analysis.py --net-dir /path/to/output_dir --labels labels.csv
```

## Citation

```bibtex
@article{https://doi.org/10.1002/alz71966_001529,
  author  = {Chen, Minheng and Chen, Tong and Jian, Xinyan and Liu, Tianming and Blamire, Andrew and O'Brien, John and Su, Li and Zhu, Dajiang},
  title   = {Morphometric Network Alterations in Alzheimer's and Lewy Body Dementia: A Jensen-Shannon Divergence Based Similarity Network Approach},
  journal = {Alzheimer's \& Dementia},
  volume  = {22},
  number  = {S2},
  pages   = {e001529},
  doi     = {10.1002/alz71966\_001529},
  year    = {2026}
}
```
