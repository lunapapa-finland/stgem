### Goal

What: 

Publish code and tool article about both ogan and wogan without dependencies to other stgem modules

Why: 
 - We may want to change the other stgem modules in the future. I have some ideas but they require time.
 - There are other frameworks. We or others could use https://ax.dev/ , for example


### Overview of refactoring

stgem contains an implementation of random, ogan and wogan without any dependency to other stgem modules.

The random, ogan, wogan code in stgem.algorithm use the implementation to stgem. In this way, stgem.algorithm.ogan becomes a proxy class for stgem.ogan 



## To Do

- [X] Refactor ModelSkeleton
- [X] Refactor logger
- [X] Refactor device
- [X] Check that all algorithms use validity
- [X] Check the different rng generators

- [X] Refactor Vector VectorValue into one single class
- [ ] Refactor signals own module
- [ ] Add step-by-step / RL SUT
- [ ] Consider Gym(nasium) enviroments as SUT, search space