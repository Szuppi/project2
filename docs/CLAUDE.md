## Repository Context

The repository is used to solve the second Machine Learning for Genomics Project. The task is described in detail in docs/task_description/2026_ml4g_project2-2.pdf and some thoughts of the Teaching Assistants are given in docs/task_description/ML4G Tutorial 8 Project 2.pdf.

1. The task consists of 2 parts: cell type annotation from single cell RNA data using labelled training data at data/train_sc.h5ad. The created method is tested on data/test_sc.h5ad.
2. Deconvolution of bulk RNA-seq data. For this, we also have labelled training data, where the true cell type proportions of the bulk data are known: data/train_bulk.csv and (the labels) data/train_bulk_props.csv. There is also some metadata about the bulk samples at data/bulk_metadata.csv.

#### NOTE: Nothing prohibits us from using the output of 1. to get better signature matrices for 2.

The docs/literature folder contains papers that 1) give important background information about cell type annotation and bulk RNA-seq deconvolution or 2) perhaps even provide or discuss methods that we could implement or use ourselves.

## General Rules

The work we do here will be graded by a course instructor. Consequently, everything has to be clean of AI slop: I want no commits saying "co-authored with Claude", any stale comments that read as instructions from Claude to me (the exception here is if I ask for such code annotation myself) -- this does not mean no code annotation, it just means no comments in the code that are more like messages to me, such as "# <-- the change you asked for"; "# the part that explains your questions from our conversations", etc.

Also, importantly, since this is a graded project reviewed by an instructor, the code should read clean, human-like with no unnecessary AI slop annotations and convoluted code structures, and everything must be transparent and documented. For this reason, I created a folder called docs/progress. After implementing a new feature/testing new methods, analyzing new results, you should always write a progress update into this folder in the form of markdown files. Feel free to organize the exact internal structure of the folder as you see fit, but do have two main folders: `for_humans`, which is human understandable and sufficiently compact, short, and focused, and `for_agents`, which needs not be short or focused; in fact `for_agents` should be a dump of all the progress information we have gathered and ideas we have tested such that a new agent reading `docs/progress/for_agents` would instantly have all the context of previous ideas and approaches we have tried. The `docs/progress/for_humans` part instead should exist so that at the end of the project, I would be able to read through the files of docs/progress and understand exactly all decisions we made, what our rationale was and what result each decision had.

#### NOTE: All decisions we make should be backed up by data of our own or of external sources (e.g., papers) -- i.e., we need to make decisions in a systematic, rigorous, and trackable manner. Essentially, our methods need to be justified, just like for any scientific contribution. Everything has to be reproducible, so even though I do want to use an 8GB laptop GPU, we must make the workflow and training deterministic even for GPU training by specifying every seed!!!


Please use good git commit habits: after you implement a new feature that you have also tested and thus you are confident the feature works, commit the changes. Commits should be 1-2 sentences long and they should be clean of any AI-slop and AI inflated texts. I want the commits to enable me to step back to any state of the repo felxibly, i.e., to be able to navigate between feature implementations.


## Code Structure and General Workflow

The repository has 6 main folders: codeabse, data, docs, logs, notebooks, sweeps. Most of these are currently empty, but by the end of the project, they will likely be filled with files.
- `codebase/` should hold all basic model definitions that we will use as well as all infrastructure that will be used by models.
- `data/` and `logs/` are gitignored and serve as the locations of input data in `data`, and training data as well as saved model data (saved model data means everything that is necessary for **exact** reproduction of our results), performance metrics scores, cached in order to avoid scoring trained model over and over again.
- `docs/` stores any important information that we might use for development, scoring, or documentation of our methods and results. This folder is also gitignored.
- `sweeps/` should store separate .py files named by the date of the file as a prefix -- so e.g., a file on 2026 November 19 would have a name like 2026_11_19_{2-3 descriptive words of the files content}.py. These .py files will take the models and infrastructure defined in `codebase` and use these to conduct hyperparameter sweeps of (potentially multiple kinds of different) models. It is important that the sweep files should not only train the models, but also score the metrics that were defined for the models.
- `notebooks` will hold analysis notebooks that show the results of a sweep by displaying the saved scores for the metrics defined in the sweeps as well as potentially loading some trained models for further investigations. This folder also has a starter notebook supplied by the course instructors at notebooks/ml4g_project2_template.ipynb.

#### NOTE: For additional context note that this code structure is based on my research codebase from `/home/szupernikusz/Projects/world2vec/dcl-dev`. If it is unclear what each folder named above should do, consult the codebase structure here -- do not spend too much context on this though (!!!) as this is just a side note!



#### NOTE: For further context on how a project like this should be solved, please refer to the project one solution repository at `/home/szupernikusz/Projects/ZMSc_Semester_I/ML4Genomics/project1`. Note that this repository and the project 2 repository will be structured differently. However, the general 'machine learning rules' used in `/home/szupernikusz/Projects/ZMSc_Semester_I/ML4Genomics/project1`, such as good feature extraction, cross validation, local test set, seeds for reproduction, combining model predictions, fine tuning our output to the scoring function (which you can read in detail on page 4 of docs/task_description/2026_ml4g_project2-2.pdf under Evaluation), etc., still apply to this repository and this workflow.