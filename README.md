# STGEM: System Testing Using Generative Models

STGEM API Version 2

STGEM is a tool for runtime verification of cyber-physical systems. It supports falsification of requirements described
in Signal Temporal Logical (STL) using robustness semantics. This is achieved by training a generative machine learning
model online to produce system inputs that yield a low robustness.

STGEM is under development, and we are adding new algorithms and features. So far, the tool implements the algorithms
presented in these articles:

- J. Peltomäki, I. Porres. Falsification of multiple requirements for cyber-physical systems using online generative
  adversarial networks and multi-armed bandits. The 6th. Intl. Workshop on Testing Extra-Functional Properties and
  Quality Characteristics of Software Systems, ITEQS
    2022. [Preprint available here](www/articles/oganfalsify-ITEQS2022-preprint.pdf).

- J. Peltomäki, F. Spencer, I. Porres. Wasserstein generative adversarial networks for online test generation for cyber
  physical systems. The 15th Intl. Workshop on Search-Based Software Testing, SBST
    2022. [Preprint available here](www/articles/wogan-sbst2022.pdf).

- J. Peltomäki, F. Spencer, I. Porres. WOGAN at the SBST 2022 CPS tool competition. The 15th Intl. Workshop on
  Search-Based Software Testing, SBST
    2022. [Preprint available here](www/articles/wogan-sbst2022-competition-preprint.pdf).

    - Related presentation videos [here](https://youtu.be/Vwxu6TtzBYs?t=8349) ([slides](www/talks/sbst2022_talk.pdf))
      and [here](https://youtu.be/Vwxu6TtzBYs?t=24952) ([slides](www/talks/sbst2022_tool_talk.pdf)).

- J. Winsten, I. Porres. WOGAN at the SBFT 2023 tool competition - Cyber-physical systems track. The 16th Intl. Workshop
  on Search-Based and Fuzz Testing, SBFT
    2023. [Preprint available here](www/articles/wogan-sbft2023-competition-preprint.pdf).

    - Related presentation
      video [here](https://www.youtube.com/watch?v=EF13eiidhA0) ([slides](www/talks/sbft2023_tool_talk.pdf)).**Cannot
      find**

- J. Peltomäki, I. Porres. Requirement falsification for cyber-physical systems using generative models. Preprint arXiv
    2023. [Preprint available here](https://arxiv.org/abs/2310.20493). The code specific for this paper is
          available [here](https://gitlab.abo.fi/stc/experiments/ogan).

- C. Menghi, P. Arcaini, W. Baptista, G. Ernst, G. Fainekos, F. Formica, S. Gon, T. Khandait, A. Kundu, G. Pedrielli, J.
  Peltomäki, I. Porres, R. Ray, M. Waga, Z. Zhang. ARCH-COMP 2023 category report: Falsification. Proceedings of 10th
  International Workshop on Applied Verification of Continuous and Hybrid Systems, ARCH23, vol. 96, pp.
  151-169. [Preprint available here](https://easychair.org/publications/paper/wFh9). The code specific for this paper is
  available [here](https://gitlab.abo.fi/stc/experiments/ogan).

- J. Winsten, V. Soloviev, J. Peltomäki, I. Porres. Adaptive test generation for unmanned aerial vehicles using
  WOGAN-UAV. [Available here](https://doi.org/10.1145/3643659.3648603). The code specific for this paper is
  available [here](https://gitlab.abo.fi/stc/experiments/wogan-uav).

- J. Peltomäki, J. Winsten, M. Methais, I. Porres. Testing cyber-physical systems with explicit output
  coverage. [Preprint available here](www/articles/EOC-ITEQS2024-preprint.pdf).**Cannot find**

Read the [CONTRIBUTING.md](CONTRIBUTING.md) file to learn how to set up stgem.

STGEM is developed at [Åbo Akademi University](https://www.abo.fi). Contact Ivan Porres ivan.porres@abo.fi for more
information.

