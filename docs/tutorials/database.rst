Store the structures in a database
==================================

TASTET keeps an ensemble in an ASE database, one row per structure, with its
metadata as key-value pairs. :func:`~tastet.io.build_database` writes the
database and a CSV copy of the metadata, and
:func:`~tastet.io.load_atoms_and_meta` reads them back:

.. code-block:: python

   from pathlib import Path

   from tastet.io import build_database, load_atoms_and_meta

   records = [
       {"configuration_id": i, "E": e} for i, e in enumerate(energies, start=1)
   ]
   build_database(Path("toy.db"), Path("toy.csv"), atoms_list, records)

   atoms_list, meta = load_atoms_and_meta("toy.db")

*meta* has one column per key. ``configuration_id`` numbers the structures
from 1, so structure ``configuration_id`` is row ``configuration_id - 1`` of
the descriptors and of the kernel built from them.
