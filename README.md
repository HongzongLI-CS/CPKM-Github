# CAPKM++ for k-means clustering

This MATLAB implementation combines k-means++ seeding with several power k-means runs. A particle swarm update repositions the centers after annealing to reduce sensitivity to the choice of initial centers.

Hongzong Li and Jun Wang, *Collaborative annealing power k-means++ clustering*, Knowledge-Based Systems 255 (2022), 109593. [Paper and DOI](https://doi.org/10.1016/j.knosys.2022.109593) · [CityUHK abstract](https://scholars.cityu.edu.hk/en/publications/collaborative-annealing-power-iki-means-clustering/)

This repository implements the original algorithm. [CAPKM++ 2.0](https://github.com/HongzongLI-CS/CAPKM2.0-Github) instead reinitializes weights during annealing and adds an inner minimization loop at each step. [Version 2.0 paper](https://doi.org/10.1016/j.knosys.2022.110241)

### Quick Start

The demo uses MATLAB with the Statistics and Machine Learning Toolbox.

From the repository directory, run `Demo` in MATLAB. The script loads SATIMAGE (`id=1`) or COIL2000 (`id=2`) and plots the assignments using the first two features.

```matlab
[resulting_label,obj_value]=CAPKM(X,p,M,N,diversity_threshold);
[resulting_label,obj_value]=CAPKM(X,p);
```



### Contact

Welcome to contact me via e-mail if you have any questions (hongzong.li.cn@gmail.com or hongzli2-c@my.cityu.edu.hk)

