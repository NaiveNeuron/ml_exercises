# Machine Learning Exercises

These notebooks are for the [Machine Learning course](http://compbio.fmph.uniba.sk/vyuka/ml/)
at the [Faculty of Mathematics, Physics and Informatics](https://fmph.uniba.sk/)
of [Comenius University](https://uniba.sk/) in Bratislava, Slovakia.
The exercises began in 2017 and cover some of the [most widely used
methods](https://polygraph-cool.github.io/kaggle_survey/#what) in machine learning.

## Using the repository

In order to use this repository, it needs to be downloaded first. If `git` is
available, this can be done as easily as running:

        $ git clone https://github.com/NaiveNeuron/ml_exercises.git

Another option is downloading the .zip file from the following link:

        https://github.com/NaiveNeuron/ml_exercises/archive/master.zip

and extracting it to a `ml_exercises` repository.

## Installing the dependences

It seems that by far the easiest way of getting all required dependences,
especially the [Jupyter notebooks](http://jupyter.readthedocs.io/en/latest/install.html)
is installing the [Anaconda distribution](https://www.anaconda.com/download/).

## Running the notebooks

Once the `jupyter` package has been installed in the previous sections, running
the notebooks should be as easy as running the following in the `ml_exercises`
directory:

        $ jupyter notebook

On Debian boxes, it is advisable to run the following command:

        $ jupyter-notebook

## Bonus assignment 6. A little Christmas magic

In [A little Christmas magic](assignment6/A_little_Christmas_magic.ipynb)
you’ll try to spot generated pictures, make a Christmas card and see
whether a message on a gift tag can fool a parcel sorter. In Part IV
you’ll use Q-learning to teach an elf to steer Santa’s sleigh. Try
the same bends yourself, then race two drivers on a road you name.

Allow 90 minutes. Complete all four parts, then choose one bonus
experiment. Start the first two cells in a fresh Colab T4 session
before you begin the quiz. The first run downloads about 18 GB.
The notebook downloads
[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
in the background and uses [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
to inspect the pictures. No API key is needed.

On a CPU, use the three embedded examples from the T4 run to compare
the results and personalise a card. You can still run the quiz and
parcel experiments. Generating new pictures requires a GPU.

### More to try over the break

**[The last lap](assignment6/The_last_lap.ipynb)** puts a language model
behind the wheel. Train an adapter using group-relative rewards, change
the reward and save a replay on a circuit named after you.

**[One last track](assignment6/One_last_track.ipynb)** lets you train
a model on your musical taste. Listen to eight pairs of clips, remix
the winning arrangement and release a song with its own cover. This
runs on a CPU with NumPy, Matplotlib, SciPy and scikit-learn.

**[Can you beat the film critic?](assignment6/Under_the_hood_of_an_LLM.ipynb)**
gives you three rival movie titles. Qwen writes them and judges the
contest. Try a rematch, change the input to the last layer to rig the
vote and make a poster.

The film notebook downloads about 1.2 GB for Qwen.
The three [poster illustrations](assignment6/stills) were generated
with [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo). Keep them
beside the notebook for the CPU version. Making new artwork adds a
2.6 GB download and uses a GPU such as a Colab T4.

The earlier [Transfer Learning tutorial](assignment6/Transfer_Learning.ipynb)
is still available.

## Issues

Should you run into any problem when trying to set up the environment for
running these notebooks, please feel free to [open an
issue](https://github.com/NaiveNeuron/ml_exercises/issues) with a detailed
description of your problem.
