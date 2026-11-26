# User requirements document

Status: draft. **No user has been asked yet.** The four profiles and their needs
are working assumptions of this study, written so that they can be tested and
then corrected in conversations with real users.

## Profiles

| Profile | Question they want answered | Decision that depends on it |
|---|---|---|
| Climate monitoring centre | Is the ocean atmosphere getting moister, and is the signal real? | statements in annual climate reports |
| National climate service | How unusual was last month? | monthly bulletin and press text |
| Model evaluation scientist | Does a climate model reproduce observed water vapour? | model assessment and tuning |
| Water cycle researcher | Do evaporation and precipitation changes agree? | budget studies |

The testable form of every need is in `config/user_requirements.csv`. The
program `python -m owcc.users` rates each one against the files of the current
release and writes the traceability table.

## How requirements are collected and kept

1. **Interview** (45 minutes, guide below), one per user, with a written summary
   that the user confirms.
2. **Translate** each need into a quantity, a unit, a limit and a test. A need
   without a test is returned to the user with a proposal.
3. **Compare** with GCOS-245 and note where the user asks for more or less.
4. **Prioritise** as must, should or could, with the reason.
5. **Trace**: requirement, product feature, test, result, open action.
6. **Feed back** with every release: which needs are now met, which are not and
   why. Requirements change; the table is versioned with the code.

Conflicts between users (for example the longest stable record against the
newest sensor) are written down with both positions before a decision.

## Interview guide

1. What do you do with water vapour or precipitation data, in one recent example?
2. Which data do you use now and what stops you from relying on them?
3. Which smallest change must the data show, over which area and period?
4. How soon after the end of a month do you need the values?
5. Which grid, time step, file format and access route fit your tools?
6. How do you want uncertainty to be expressed, and what would you do with it?
7. What would make you stop using the data set?
8. May we show you a prototype in four weeks and ask again?

## Short questionnaire (for many users)

| No. | Question | Answer type |
|---|---|---|
| 1 | Main use | monitoring, services, model evaluation, research, other |
| 2 | Longest delay you accept | days |
| 3 | Coarsest grid you accept | degrees |
| 4 | Need for uncertainty per cell | not needed, helpful, required |
| 5 | Preferred access | file download, web interface, program interface |
| 6 | One missing feature | free text |

Personal data are collected only as far as needed to answer the user, with their
consent, and are not part of this repository.
