# Contributing

Corrections are the most useful contribution.

## Report a mistake

Open an issue with the page's address or file, the scene or section, what it says, and what it should say. A page number in the book or a small counterexample helps most.

## Ask for a correction or removal as an author or publisher

Open an issue and name the page and the passage. If you would rather not write in public, use "Report a vulnerability" on the repository's Security tab, which sends a private message.

## Send a change

1. Change the page, or its files in `assets/`. A listing on a page is a copy: edit the file in `code/`, then run `python3 tools/listings.py --write books/<book>/<page>.html`.
2. A number on a page comes from a script in `checks/`. Change the script, run it, and commit the new result in `data/`.
3. Run `python3 tools/check.py --tests`.
4. Open a pull request that says what was wrong and how you know. The automatic check starts after the maintainer approves the run.

This repository is exported from a private working copy. Accepted changes are carried over there, and come back with the next export.

By contributing you agree that your code is released under the MIT licence, and your text and figures under CC BY-NC-SA 4.0.

New books are added only when their licence clearly allows adaptations.
