# CAPKM++ for k-means clustering

This MATLAB implementation combines k-means++ seeding with several power k-means runs to reduce sensitivity to the initial cluster centers. After annealing, a particle swarm update repositions the centers.

## Cite the original CAPKM++ implementation

Hongzong Li and Jun Wang (2022). *Collaborative annealing power k-means++ clustering*. Knowledge-Based Systems, 255, Article 109593. [DOI 10.1016/j.knosys.2022.109593](https://doi.org/10.1016/j.knosys.2022.109593)

```bibtex
@article{KBS-Li-Wang2022,
  author  = {Li, Hongzong and Wang, Jun},
  title   = {Collaborative annealing power k-means++ clustering},
  journal = {Knowledge-Based Systems},
  year    = {2022},
  volume  = {255},
  pages   = {109593},
  doi     = {10.1016/j.knosys.2022.109593}
}
```

[CityUHK abstract](https://scholars.cityu.edu.hk/en/publications/collaborative-annealing-power-iki-means-clustering/)

The [CAPKM++ 2.0 implementation](https://github.com/HongzongLI-CS/CAPKM2.0-Github) reinitializes weights during annealing and adds an inner minimization loop at each step. [Version 2.0 paper](https://doi.org/10.1016/j.knosys.2022.110241)

### Quick Start

The demo uses MATLAB with the Statistics and Machine Learning Toolbox.

From the repository directory, run `Demo` in MATLAB. The script loads SATIMAGE (`id=1`) or COIL2000 (`id=2`) and plots the assignments using the first two features.

```matlab
[resulting_label,obj_value]=CAPKM(X,p,M,N,diversity_threshold);
[resulting_label,obj_value]=CAPKM(X,p);
```



### Contact

Welcome to contact me via e-mail if you have any questions (hongzong.li.cn@gmail.com or hongzli2-c@my.cityu.edu.hk)
