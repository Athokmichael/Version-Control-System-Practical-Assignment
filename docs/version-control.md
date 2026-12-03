# Version control notes

Author: Athok

This practical uses Git, a distributed version control system, to keep the supply-chain experiments reproducible.

## Local version control

A local system such as the early Revision Control System stores history on one computer. The developer can save versions of a file, but nobody else has a copy of that history. If that computer is lost, the history is lost. Collaboration means passing files by hand.

## Centralized version control

A centralized system such as Subversion keeps one official history on a server. Every collaborator checks out a working copy and sends changes back to that server. The server is the only place that holds the full history. People can work together, but they need the server to commit, branch, or read the history. If the server is unavailable, the group cannot record new versions.

## Distributed version control

Git is distributed. Cloning a repository copies the full history, not only the latest files. Athok can commit on this machine without a network connection, then push that history to GitHub when the work is ready. A classmate can clone the same repository, commit on another machine, and merge the two histories. There is no single computer that must be online for a commit to exist.

## Workflow used in this assignment

1. The assignment brief was taken from the public repository `Peter26JumaOchieng/Version-Control-System-Practical-Assignment`.
2. The DataCo supply-chain dataset was downloaded from Mendeley Data (DOI 10.17632/8gx2fvg2k6.5) and kept outside Git because the file is about 91 MB.
3. The cleaning, training, and evaluation code lives in `src/run_assignment.py`.
4. Each commit on this project is authored by Athok (`athokpriscilla@gmail.com`).
5. The remote on GitHub is the shared copy. The local repository remains a complete history even before a push.
