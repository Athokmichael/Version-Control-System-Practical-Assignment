# Version control notes

This practical uses Git, a distributed version control system, to keep the supply-chain experiments reproducible.

## Local version control

A local system such as the early Revision Control System stores history on one computer. The developer can save versions of a file, but nobody else has a copy of that history. If that computer is lost, the history is lost. Collaboration means passing files by hand.

## Centralized version control

A centralized system such as Subversion keeps one official history on a server. Every collaborator checks out a working copy and sends changes back to that server. The server is the only place that holds the full history. People can work together, but they need the server to commit, branch, or read the history. If the server is unavailable, the group cannot record new versions.

## Distributed version control

Git is distributed. Cloning a repository copies the full history, not only the latest files. A commit can be made on this machine without a network connection, then pushed to GitHub when the work is ready. A classmate can clone the same repository, commit on another machine, and merge the two histories. There is no single computer that must be online for a commit to exist.

## Workflow used in this assignment

1. The assignment brief was taken from the public repository `Peter26JumaOchieng/Version-Control-System-Practical-Assignment`.
2. The DataCo supply-chain dataset was downloaded from Mendeley Data (DOI 10.17632/8gx2fvg2k6.5) and kept outside Git because the file is about 91 MB.
3. The cleaning, training, and evaluation code lives in `src/run_assignment.py`.
4. The remote on GitHub is the shared copy. The local repository remains a complete history even before a push.

## Reproduce a collaborative Git workflow

```bash
git clone https://github.com/Athokmichael/Version-Control-System-Practical-Assignment.git
cd Version-Control-System-Practical-Assignment
git switch -c complete-model-evaluation
# Make changes, run the application and tests, inspect the diff.
git diff --check
git status --short
git add README.md requirements-evaluation.txt requirements-evaluation-lock.txt src tests docs evaluation-results
git commit -m "Complete reproducible supply-chain evaluation and analysis"
git push -u origin complete-model-evaluation
```

Open a pull request from the feature branch to `main`, have a collaborator review it, and merge after checks pass. To incorporate later changes, fetch and merge the target branch, resolve conflicting source code deliberately, then rerun experiments to regenerate affected metrics. `git log --oneline --graph --all` and `git show <commit>` provide the change history and review evidence. A workflow description is not proof that a teammate reviewed the work; no team participation is claimed here.

Git can branch, commit and inspect existing history offline. Subversion working copies can also make local edits and use some cached information offline, while recording centralized revisions requires the server. A remote copy provides redundancy, but all systems still benefit from backups.
