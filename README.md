# yarML

yarML extends [yarGen](https://github.com/Neo23x0/yarGen) by Florian Roth with tools that **measure** the rules yarGen generates, and with optional features tested against that measure:

| Feature | What it does | Status |
|---|---|---|
| Evaluation harness (`yarml.experiment`, `yarml.evaluate`) | splits a labelled corpus into train/test files per family, runs yarGen on the train files, measures detection on the test files and false positives on goodware | core |
| Rule validation (`yarml.validate_rules`, `experiment --validate`) | drops the rules that match goodware the rules will not be measured on | **recommended** |
| Count-first strings (`--string-rank count`) | simple rules take the strings found in more training samples first, then the highest scores | **recommended** |
| Capstone opcodes (`--opcodes-mode capstone`) | disassembled instruction windows with wildcards, filtered with a goodware opcode database | optional |
| ML string scorer (`--ml`) | character-level CNN that adds a bonus to yarGen's string scores | experimental |
| ML opcode scorer (`--opcodes-rank ml`) | logistic regression that ranks the opcode patterns of a rule | experimental |
| DL string ranker (`yarml.train_string_ranker`) | character CNN that picks rule strings, compared offline with yarGen's choice | experimental, offline only |

All features are opt-in. Without the new options yarGen generates the same rules as upstream. The original yarGen documentation follows [below](#yargen).

> **Malware handling.** The evaluation needs real malware. Run it in an isolated analysis VM (the results below come from an offline FLARE VM). Bring back only text results, and never commit samples, rules generated from them or datasets built from them. `.gitignore` excludes the usual folders.

## Results

**Setup**
- Dataset: [MOTIF](https://github.com/boozallen/MOTIF), the families with at least 5 samples. That gives 165 families, 1,678 train files and 743 test files (30% of every family, seed 42).
- Goodware: 75,370 files from `Program Files`, split by content into two halves:
  - a database/validation half (31,833 unique files);
  - an evaluation half (38,013 files; 37,892 in the last run, after a few files changed on the VM), used only to count false positives.
- *Strict detection*: a test file counts as detected only by a rule whose source samples all belong to its own family. `report.md` also shows "own family" detection. That one counts super rules that span several families, so it is higher.

| yarGen options | Strict detection | FP files (of ~38,000) |
|---|---:|---:|
| default | 67.0% | 756 |
| default + validation | 66.1% | 12 |
| `--string-rank count` | 69.6% | 850 |
| **`--string-rank count` + validation** | **67.3%** | **13** |
| `--opcodes` (upstream raw-byte opcodes) | 51.0% | 23 |
| `--opcodes --opcodes-mode capstone --opcodes-super-require --opcodes-min 1` | 61.6% | 25 |
| the same + validation | 61.0% | 8 |

**What the experiments showed**
- **The best rules come from two changes without ML: count-first strings and validation.** Against default yarGen, detection goes from 67.0% to 67.3% and false positives from 756 to 13.
- **Validation removes 98% of the false positives for 0.9 points of detection.**
  - It drops 97 of 2,911 rules, and they are generic. Some are super rules spanning many families: 6.1 on average, against 1.7 for all super rules. Others are built from installer and archiver code (NSIS, Inno Setup, 7-Zip), MSVC runtime strings or Windows error messages.
  - Allowing 1 or 5 validation hits per rule gives 66.5% / 30 FP and 66.8% / 48 FP.
- **Count-first strings generalize better than yarGen's score order.**
  - For simple rules yarGen orders strings by its heuristic score and ignores how many training samples contain them. With `--string-rank count`, simple rules alone detect 67.8% of the test files instead of 61.2%.
  - The strings are also more generic: validation drops 143 rules instead of 97. Validated, count-first still wins at every threshold: 67.3% / 13 FP against 66.1% / 12 with no hit allowed, 68.9% / 33 against 66.5% / 30 with 1 hit, 69.3% / 63 against 66.8% / 48 with 5 hits.
- **Capstone opcodes beat yarGen's raw-byte opcodes**: 61.6% against 51.0% detection, at about the same number of false positives. They add nothing once the rules are validated.
- **The ML scorers did not improve the rules.**
  - The string CNN was retrained on family-level labels and reached a validation AUC of 0.87 on unseen families. As a bonus it tied with yarGen: 77.9% against 78.6% own-family detection.
  - The signed variant lowered strict detection to 62.0%. A trivial filter on super rules did better at every FP level.
  - The opcode scorer covered fewer test files than yarGen's own sample count: 63.8% against 73.3%, with 3 opcodes per rule.
  - A larger DL string ranker was compared offline: a CNN with kernels 3/5/7 and context features, trained on 800,000 strings per fold. Picking each rule's strings, it covered 56.1% of the test files with 8 or more strings, against 52.1% for yarGen's real rules and 58.4% for the simple count order. Count + model reached 58.8%, so the model adds almost nothing to the count. This comparison is what led to `--string-rank count`.
- **Ceilings explain why.**
  - Of the 245 test files that yarGen misses, only 49 (6.6% of the test files) share 8 or more usable strings with a training file of their family. 110 share 1 to 7, 81 share none or only very common ones, and 5 are blocked by the filesize condition.
  - Where a good string choice exists, yarGen already detects 89.9%.
  - Even a perfect opcode ranking would reach 65.3%, below plain validation.

## Installation

```
pip install -r requirements.txt
python yarGen.py --update
```

- Python 3.9 or later.
- `--update` downloads the yarGen goodware databases into `./dbs` (about 1 GB).
- TensorFlow is optional. It is only needed to train a string scorer (`yarml.train_string_scorer`), because yarGen `--ml` runs the models with NumPy.

## Recommended workflow: generate, then validate

```
python yarGen.py -m samples\family --string-rank count -o rules.yar
python -m yarml.validate_rules -r rules.yar -g D:\goodware
```

- `--string-rank count` changes only which strings simple rules take; the default is still yarGen's score order.

- `rules_validated.yar` keeps the rules that match no file under `D:\goodware`, with their text unchanged.
- `rules_validated.validation.json` lists the dropped rules, the number of files each one matched and a few examples.
- Use as much goodware as you can. The systems you will scan with the rules are a good start.
- `--max-hits K` keeps the rules that match at most K files.

To also *measure* false positives, split the goodware by content first. Then validate on one half and measure on the other:

```
python -m yarml.goodware_split -g "C:\Program Files" --out results\goodware_split.json
python -m yarml.validate_rules -r rules.yar --goodware-split results\goodware_split.json
```

`--goodware-split` validates on the `db_unique` half of the split. `yarml.evaluate` and `yarml.experiment` count false positives on its `eval` half.

## Evaluating yarGen configurations

1. Put the malware in a `corpus\<family>\<samples>` layout. For MOTIF:
   ```
   python -m yarml.motif_to_corpus --motif-dir MOTIF_defanged --jsonl dataset\motif_dataset.jsonl --corpus C:\corpus
   ```
2. Split the goodware (see above).
3. Run the experiment:
   ```
   python -m yarml.experiment --corpus C:\corpus --goodware-split results\goodware_split.json --out results\run1 --config baseline --config "baseline|--string-rank count" --min-family-size 5 --validate
   ```

**Configurations.** Each `--config` is `baseline` or `ml:<weight>`, optionally followed by `|` and extra yarGen arguments.

**What a run does**
- It splits every family 70/30, seeded and by content hash, and hard-links the train files.
- It runs yarGen once per configuration with `PYTHONHASHSEED=0`, so runs are reproducible.
- It scans each rule set on the test files and on the goodware.

**Options**
- `--validate` adds a `<config>_validated` result for every configuration. It is computed from the same scans, so it costs one extra scan of the validation files.
- `--reuse-rules` skips yarGen when `<out>\<config>.yar` already exists.

**Output**
- `split.json`
- `<config>.yar` and `<config>.yargen.log`
- `report.json`: summary, per family, per rule, FP files and, for each test file, the rules that matched it. Strict detection is computed from these per-file hits.
- `report.md`

To evaluate a single rule file:

```
python -m yarml.evaluate -r rules.yar -m corpus -g goodware --train-corpus train -o report.json
```

## Capstone opcodes

yarGen's `--opcodes` takes the first 16 raw bytes after runs of zeros in the entry point section. Those bytes contain addresses that change with every build. `--opcodes-mode capstone` instead disassembles the executable sections and turns windows of 6 instructions into hex strings. Relative branch targets, 4-byte displacements and in-image addresses become wildcards:

```
$op0 = { 8B 45 08 E8 ?? ?? ?? ?? 85 C0 74 ?? A1 ?? ?? ?? ?? }
```

Patterns found in goodware are removed with an opcode database, built from the `db_unique` half of a goodware split. For production use, `goodware_split --db-ratio 1` puts all files in that half.

```
python -m yarml.build_opcode_db --split results\goodware_split.json --out dbs\good-capopcodes.npz
python yarGen.py -m samples --opcodes --opcodes-mode capstone --opcodes-super-require --opcodes-min 1
```

| Option | Effect |
|---|---|
| `--opcodes-super-require` | drop super rules without an opcode shared by all their files |
| `--opcodes-min K` | rules with strings require K of their opcodes instead of all |
| `-n N` | opcodes per rule (default 3) |
| `--opcodes-max N` | candidate patterns kept per sample (default 1000) |
| `--opcodes-workers N` | disassembly processes |

Samples without usable strings get opcode-only rules.

## ML plug-ins (experimental)

### String scorer

```
python yarGen.py -m samples --ml --ml-weight 1.0 --ml-mode bonus
```

- `bonus` adds up to `10 × weight` points to every string score.
- `signed` adds between `-10 × weight` and `+10 × weight` points.
- The default model is `model\string_scorer_cnn_v2_16GB.json`.
- The models run with NumPy (`--ml-engine auto`, the default). TensorFlow is optional.

To train a new model from the train files of an experiment, on the analysis VM:

```
python -m yarml.build_string_dataset --corpus C:\corpus --split results\run1\split.json --out C:\dataset
python -m yarml.train_string_scorer --data C:\dataset --out model\string_scorer_v3
python yarGen.py -m samples --ml --ml-model model\string_scorer_v3.json
```

### Opcode scorer

```
python -m yarml.build_opcode_dataset --corpus C:\corpus --split results\run1\split.json --out C:\opcode_ds
python -m yarml.train_opcode_scorer --data C:\opcode_ds --out model\opcode_scorer.npz
python yarGen.py -m samples --opcodes --opcodes-mode capstone --opcodes-rank count+ml
```

### DL string ranker (offline comparison)

```
python -m yarml.build_string_ranking --corpus C:\corpus --split results\run1\split.json --rules results\run1\baseline.yar --out C:\string_ranking
python -m yarml.train_string_ranker --data C:\string_ranking --out C:\string_ranking\string_ranker
```

- `build_string_ranking` lists, for every training file, the strings a simple rule can use. Each string gets its training-sample count and a held-out label: whether it is in another training file of the family that was set aside. It also records the test files that contain the string, and scans the strings of yarGen's real rules (`--rules`) on the same test files.
- `train_string_ranker` trains the model on family folds. It then reports how many test files are covered when each rule's strings are picked by yarGen, by the count, by the model, or by count + model.

### Ceilings

Two tools measure the best result that any model could reach:
- `yarml.build_opcode_dataset` prints how many test files a perfect choice of opcodes could cover.
- `yarml.string_ceiling` counts, for every test file, the usable strings it shares with each training file of its family.

## Repository layout

| Path | Content |
|---|---|
| `yarGen.py` | yarGen with the yarML options |
| `yarml/` | Python package, see below |
| `model/`, `token/` | default string scorer: bundle `string_scorer_cnn_v2_16GB.json`, Keras `.h5` model, tokenizer |
| `3rdparty/strings.xml` | PEStudio string list, used by yarGen when present |
| `dbs/` | goodware databases (downloaded with `--update` or built locally, not in git) |

| Module (`python -m yarml.<module>`) | Purpose |
|---|---|
| `experiment` | compare yarGen configurations on a train/test split |
| `evaluate` | detection and false positives of a rule file |
| `validate_rules` | drop the rules that match goodware |
| `goodware_split` | split goodware by content into database and evaluation halves |
| `motif_to_corpus` | sort the MOTIF dataset into `corpus\<family>\` |
| `fix_rules` | repair rule files written by older yarGen versions |
| `opcode_extractor` | Capstone opcode patterns of a PE file |
| `build_opcode_db` | goodware opcode database |
| `string_scorer`, `numpy_model` | ML string scorer; NumPy inference for Keras `.h5` models |
| `build_string_dataset`, `train_string_scorer` | training of the string scorer |
| `build_opcode_dataset`, `opcode_scorer`, `train_opcode_scorer` | opcode scorer and opcode ceiling |
| `string_ceiling` | ceiling of string selection |
| `build_string_ranking`, `train_string_ranker` | DL string ranker and its offline comparison with yarGen's choice |

---

[![Inactively Maintained](https://img.shields.io/badge/Maintenance%20Level-Inactively%20Maintained-yellowgreen.svg)](https://gist.github.com/cheerfulstoic/d107229326a01ff0f333a1d3476e068d)

# yarGen
                       _____
        __ _____ _____/ ___/__ ___
       / // / _ `/ __/ (_ / -_) _ \
       \_, /\_,_/_/  \___/\__/_//_/
      /___/  Yara Rule Generator
             Florian Roth, July 2020, Version 0.23.2
    
      Note: Rules have to be post-processed
      See this post for details: https://medium.com/@cyb3rops/121d29322282

### What does yarGen do?

yarGen is a generator for [YARA](https://github.com/plusvic/yara/) rules

The main principle is the creation of yara rules from strings found in malware files while removing all strings that also appear in goodware files. Therefore yarGen includes a big goodware strings and opcode database as ZIP archives that have to be extracted before the first use.

In version 0.24.0, yarGen introduces an output option (`--ai`). This feature generates a YARA rule with an expanded set of strings and includes instructions tailored for an AI. I suggest employing ChatGPT Plus with model 4 to refine these rules. Activating the `--ai` flag appends the instruction text to the `yargen_rules.yar` output file, which can subsequently be fed into your AI for processing.

With version 0.23.0 yarGen has been ported to Python3. If you'd like to use a version using Python 2, try a previous release. (Note that the download location for the pre-built databases has changed, since the database format has been changed from the outdated `pickle` to `json`. The old databases are still available but in an old location on our web server only used in the old yarGen version <0.23) 

Since version 0.12.0 yarGen does not completely remove the goodware strings from the analysis process but includes them with a very low score depending on the number of occurrences in goodware samples. The rules will be included if no
better strings can be found and marked with a comment /* Goodware rule */.
Force yarGen to remove all goodware strings with --excludegood. Also since version 0.12.0 yarGen allows to place the "strings.xml" from [PEstudio](https://winitor.com/) in the program directory in order to apply the blacklist definition during the string analysis process. You'll get better results.

Since version 0.14.0 it uses naive-bayes-classifier by Mustafa Atik and Nejdet Yucesoy in order to classify the string and detect useful words instead of compression/encryption garbage.

Since version 0.15.0 yarGen supports opcode elements extracted from the `.text` sections of PE files. During database creation it splits the `.text` sections with the regex [\x00]{3,} and takes the first 16 bytes of each part
to build an opcode database from goodware PE files. During rule creation on sample files it compares the goodware opcodes with the opcodes extracted from the malware samples and removes all opcodes that also appear in the goodware
database. (there is no further magic in it yet - no XOR loop detection etc.) The option to activate opcode integration is '--opcodes'.

Since version 0.17.0 yarGen allows creating multiple databases for opcodes and strings. You can now easily create a new database by using "-c" and an identifier "-i identifier" e.g. "office". It will then create two new
database files named "good-strings-office.db" and "good-opcodes-office.db" that will be initialized during startup with the built-in databases.

Since version 0.18.0 yarGen supports extra conditions that make use of the `pe` module. This includes [imphash](https://www.fireeye.com/blog/threat-research/2014/01/tracking-malware-import-hashing.html) values and the PE file's exports. We provide pre-generated imphash and export databases.

Since version 0.19.0 yarGen support a 'dropzone' mode in which it initializes all strings/opcodes/imphashes/exports only once and queries a given folder for new samples. If it finds new samples dropped to the folder, it creates rules for these samples, writes the YARA rules to the defined output file (default: yargen_rules.yar) and removes the dropped samples. You can specify a text file (`-b`) from which the identifier is read. The reference parameter (`-r`) has also been extended so that it can be a text file on disk from which the reference is read. E.g. drop two files named 'identifier.txt' and 'reference.txt' together with the samples to the folder and use the parameters `-b ./dropzone/identifier.txt` and `-r ./dropzone/reference.txt` to read the respective strings from the files each time an analysis starts.

Since version 0.20.0 yarGen supports the extraction and use of hex encoded strings that often appear in weaponized RTF files.

The rule generation process also tries to identify similarities between the files that get analyzed and then combines the strings to so called **super rules**. The super rule generation does not remove the simple rule for the files that have been combined in a single super rule. This means that there is some redundancy when super rules are created. You can suppress a simple rule for a file that was already covered by super rule by using --nosimple.

### Installation

1. Make sure you have at least 4GB of RAM on the machine you plan to use yarGen (8GB if opcodes are included in rule generation, use with --opcodes)
2. Install all dependencies with `pip install -r requirements.txt` (or `pip3 install -r requirements.txt`)
3. Run `python yarGen.py --update` to automatically download the built-in databases. The are saved into the  './dbs' sub folder. (Download: 913 MB)
4. See help with `python yarGen.py --help` for more information on the command line parameters

### Memory Requirements

Warning: yarGen pulls the whole `goodstring` database to memory and uses at least 3 GB of memory for a few seconds - 6 GB if opcodes evaluation is activated (--opcodes).

I've already tried to migrate the database to sqlite but the numerous string comparisons and lookups made the analysis painfully slow.

# Post-Processing Video Tutorial

[![YARA rule post-processing video tutorial](https://img.youtube.com/vi/y8oAjIjZMIg/0.jpg)](https://medium.com/@cyb3rops/how-to-post-process-yara-rules-generated-by-yargen-121d29322282)

# Multiple Database Support

yarGen allows creating multiple databases for opcodes or strings. You can easily create a new database by using "-c" for new database creation and "-i identifier" to give the new database a unique identifier as e.g. "office". It will the create two new database files named "good-strings-office.db" and "good-opcodes-office.db" that will from then on be initialized during startup with the built-in databases.

### Database Creation / Update Example

Create a new strings and opcodes database from an Office 2013 program directory:
```
yarGen.py -c --opcodes -i office -g /opt/packs/office2013
```
The analysis and string extraction process will create the following new databases in the "./dbs" sub folder.
```
good-strings-office.db
good-opcodes-office.db
```
The values from these new databases will be automatically applied during the rule creation process because all *.db files in the sub folder "./dbs" will be initialized during startup.

You can update the once created databases with the "-u" parameter
```
yarGen.py -u --opcodes -i office -g /opt/packs/office365
```
This would update the "office" databases with new strings extracted from files in the given directory.

## Command Line Parameters

This is the upstream list. The yarML options (`--string-rank`, `--opcodes-mode`, `--opcodes-*`, `--ml*`) are described [at the top](#yarml), and `python yarGen.py --help` lists them all.

```
usage: yarGen.py [-h] [-m M] [-y min-size] [-z min-score] [-x high-scoring]
                 [-w superrule-overlap] [-s max-size] [-rc maxstrings]
                 [--excludegood] [-o output_rule_file] [-e output_dir_strings]
                 [-a author] [-r ref] [-l lic] [-p prefix] [-b identifier]
                 [--score] [--strings] [--nosimple] [--nomagic] [--nofilesize]
                 [-fm FM] [--globalrule] [--nosuper] [--update] [-g G] [-u]
                 [-c] [-i I] [--dropzone] [--nr] [--oe] [-fs size-in-MB]
                 [--noextras] [--debug] [--trace] [--opcodes] [-n opcode-num]

yarGen

optional arguments:
  -h, --help            show this help message and exit

Rule Creation:
  -m M                  Path to scan for malware
  -y min-size           Minimum string length to consider (default=8)
  -z min-score          Minimum score to consider (default=0)
  -x high-scoring       Score required to set string as 'highly specific
                        string' (default: 30)
  -w superrule-overlap  Minimum number of strings that overlap to create a
                        super rule (default: 5)
  -s max-size           Maximum length to consider (default=128)
  -rc maxstrings        Maximum number of strings per rule (default=20,
                        intelligent filtering will be applied)
  --excludegood         Force the exclude all goodware strings

Rule Output:
  -o output_rule_file   Output rule file
  -e output_dir_strings
                        Output directory for string exports
  -a author             Author Name
  -r ref                Reference (can be string or text file)
  -l lic                License
  -p prefix             Prefix for the rule description
  -b identifier         Text file from which the identifier is read (default:
                        last folder name in the full path, e.g. "myRAT" if -m
                        points to /mnt/mal/myRAT)
  --score               Show the string scores as comments in the rules
  --strings             Show the string scores as comments in the rules
  --nosimple            Skip simple rule creation for files included in super
                        rules
  --nomagic             Don't include the magic header condition statement
  --nofilesize          Don't include the filesize condition statement
  -fm FM                Multiplier for the maximum 'filesize' condition value
                        (default: 3)
  --globalrule          Create global rules (improved rule set speed)
  --nosuper             Don't try to create super rules that match against
                        various files

Database Operations:
  --update              Update the local strings and opcodes dbs from the
                        online repository
  -g G                  Path to scan for goodware (dont use the database
                        shipped with yaraGen)
  -u                    Update local standard goodware database with a new
                        analysis result (used with -g)
  -c                    Create new local goodware database (use with -g and
                        optionally -i "identifier")
  -i I                  Specify an identifier for the newly created databases
                        (good-strings-identifier.db, good-opcodes-
                        identifier.db)

General Options:
  --dropzone            Dropzone mode - monitors a directory [-m] for new
                        samples to processWARNING: Processed files will be
                        deleted!
  --nr                  Do not recursively scan directories
  --oe                  Only scan executable extensions EXE, DLL, ASP, JSP,
                        PHP, BIN, INFECTED
  -fs size-in-MB        Max file size in MB to analyze (default=10)
  --noextras            Don't use extras like Imphash or PE header specifics
  --debug               Debug output
  --trace               Trace output

Other Features:
  --opcodes             Do use the OpCode feature (use this if not enough high
                        scoring strings can be found)
  -n opcode-num         Number of opcodes to add if not enough high scoring
                        string could be found (default=3)
```

## Best Practice

See the following blog posts for a more detailed description on how to use yarGen for YARA rule creation: 

[How to Write Simple but Sound Yara Rules - Part 1](https://www.bsk-consulting.de/2015/02/16/write-simple-sound-yara-rules/)

[How to Write Simple but Sound Yara Rules - Part 2](https://www.bsk-consulting.de/2015/10/17/how-to-write-simple-but-sound-yara-rules-part-2/)

[How to Write Simple but Sound Yara Rules - Part 3](https://www.bsk-consulting.de/2016/04/15/how-to-write-simple-but-sound-yara-rules-part-3/)
  
## Screenshots

![Generator Run](./screens/yargen-running.png)

![Output Rule](./screens/output-rule-0.14.1.png)

As you can see in the screenshot above you'll get a rule that contains strings, which are not found in the goodware strings database. 

You should clean up the rules afterwards. In the example above, remove the strings $s14, $s17, $s19, $s20 that look like random code to get a cleaner rule that is more likely to match on other samples of the same family.

To get a more generic rule, remove string $s5, which is very specific for this compiled executable.
 
## Examples

### Dropzone Mode (Recommended)

Monitors a given folder (-m) for new samples, processes the samples, writes YARA rules to the set output file (default: yargen_rules.yar) and deletes the folder contents afterwards.

```python yarGen.py -a "yarGen Dropzone" --dropzone -m /opt/mal/dropzone```

WARNING: All files dropped to the set dropzone will be removed!

In the following example two files named `identifier.txt` and `reference.txt` are read and used for the `reference` and as identifier in the YARA rule sets. The files are read at each iteration and not only during initialization. This way you can pass specific strings to each dropzone rule generation.

```python yarGen.py --dropzone -m /opt/mal/dropzone -b /opt/mal/dropzone/identifier.txt -r /opt/mal/dropzone/reference.txt```

### Use the shipped database (FAST) to create some rules

```python yarGen.py -m X:\MAL\Case1401```

Use the shipped database of goodware strings and scan the malware directory 
"X:\MAL" recursively. Create rules for all files included in this directory and 
below. A file named 'yargen_rules.yar' will be generated in the current 
directory. 

### Show the score of the strings as comment

yarGen will by default use the top 20 strings based on their score. To see how a
certain string in the rule scored, use the "--score" parameter.

```python yarGen.py --score -m X:\MAL\Case1401```

### Use only strings with a certain minimum score

In order to use only strings for your rules that match a certain minimum score use the "-z" parameter. It is a good pratice to first create rules with "--score" and than perform a second run with a minimum score set for you sample set via "-z".  

```python yarGen.py --score -z 5 -m X:\MAL\Case1401```

### Preset author and reference

```python yarGen.py -a "Florian Roth" -r "http://goo.gl/c2qgFx" -m /opt/mal/case_441 -o case441.yar```

### Add opcodes to the rules

```python yarGen.py --opcodes -a "Florian Roth" -r "http://goo.gl/c2qgFx" -m /opt/mal/case33 -o rules33.yar```

### Show debugging output

```python yarGen.py --debug -m /opt/mal/case_441```

### Create a new goodware strings database

```python yarGen.py -c --opcodes -g /home/user/Downloads/office2013 -i office```

This will generate two new databases for strings and opcodes named:
- good-strings-office.db
- good-opcodes-office.db

The new databases will automatically be initialized during startup and are from then on used for rule generation.

### Update a goodware strings database (append new strings, opcodes, imphashes, exports to the old ones)

```python yarGen.py -u -g /home/user/Downloads/office365 -i office```

### My Best Pratice Command Line

```python yarGen.py -a "Florian Roth" -r "Internal Research" -m /opt/mal/apt_case_32```

# db-lookup.py

A tool named `db-lookup.py`, which was introduced with version 0.18.0 allows you to query the local databases in a simple command line interface. The interface takes an input value, which can be `string`, `export` or `imphash` value, detects the query type and then performs a lookup in the loaded databases. This allows you to query the yarGen databases with `string`, `export` and `imphash` values in order to check if this value appears in goodware that has been processed to generate the databases.

This is a nice feature that helps you ta answer the following questions:

* Does this string appear in goodware samples of my database?
* Does this export name appear in goodware samples of my database?
* Does a sample in my goodware database has this imphash?

However, there are several drawbacks:

* It does only match on the full string (no contains, no startswith, no endswith)
* Opcode lookup is not supported (yet)

I plan to release a new project named `Valknut` which extracts overlapping byte sequences from samples and creates searchable databases. This project will be the new backend API for yarGen allowing all kinds of queries, opcodes and string values, ascii and wide formatted.

