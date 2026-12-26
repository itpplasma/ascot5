"""Test functionality of a5py.
"""
import numpy as np
import h5py
import time
import unyt
import unittest
import datetime
import subprocess
import importlib
import os
from pathlib import Path
import shutil
import tempfile
import matplotlib.pyplot as plt

import a5py.routines.plotting as a5plt
from a5py import Ascot, AscotInitException, AscotIOException
from a5py.ascot5io.coreio import fileapi
from a5py.ascot5io.state import State
from a5py.ascot5io.marker import Marker

class TestGuidingCenterTransform(unittest.TestCase):
    """Check native particle initialization against a uniform-field invariant."""

    def test_uniform_field_momentum_order(self):
        import ctypes
        from a5py.ascotpy.libascot import _LIBASCOT

        with tempfile.TemporaryDirectory() as directory:
            a5 = Ascot(str(Path(directory)/"uniform.h5"), create=True)
            a5.data.create_input("B_TC", bxyz=np.array([2.4, 0.7, 0.4]),
                                 jacobian=np.zeros((3, 3)), rhoval=0.5,
                                 activate=True)
            mrk = Marker.generate("prt", 4, species="H")
            mrk.update(r=np.full(4, 5.)*unyt.m,
                       phi=np.array([-150., -30., 45., 120.])*unyt.deg,
                       z=np.full(4, .1)*unyt.m,
                       vr=np.full(4, 1e6)*unyt.m/unyt.s,
                       vphi=np.full(4, -2e6)*unyt.m/unyt.s,
                       vz=np.full(4, .5e6)*unyt.m/unyt.s)
            a5.data.create_input("prt", **mrk, activate=True)
            a5.input_init(bfield=True)
            try:
                values = []
                for order in (0, 1):
                    _LIBASCOT.gctransform_setorder(ctypes.c_int(order))
                    a5.simulation_initmarkers()
                    self.assertTrue(all(a5._inistate[i].err == 0 for i in range(4)))
                    values.append(np.array([[getattr(a5._inistate[i], key)
                        for key in ("ppar", "mu", "zeta")] for i in range(4)]))
                np.testing.assert_allclose(values[1], values[0], rtol=2e-14, atol=0)
            finally:
                _LIBASCOT.gctransform_setorder(ctypes.c_int(1))
                a5.simulation_free(markers=True)
                a5.input_free()


class TestAscot5IO(unittest.TestCase):
    """Class to test `ascot5io` module.
    """

    def setUp(self):
        """Initialize name for the file used in testing.
        """
        self.testfilename = "unittest.h5"

    def test_io_operations(self):
        """Test Ascot5IO operations that affect the contents of the HDF5 file.
        """
        a5 = Ascot(self.testfilename, create=True)
        ETC = {"exyz" : np.array([0,0,0])}

        # Add one group
        grp = a5.data.create_input("E_TC", ETC)

        # Verify it was added to Ascot5IO
        self.assertTrue("efield" in a5.data,
                        "Parent group not found in Ascot5IO.")
        self.assertTrue(grp in a5.data["efield"],
                        "Data group not found in Ascot5IO.")

        # Verify it was added to HDF5.
        with h5py.File(self.testfilename, "r") as h5:
            self.assertTrue("efield" in h5,
                            "Parent group not found in HDF5.")
            self.assertTrue(grp in h5["efield"],
                            "Data group not found in HDF5.")

        # Verify it became the active group.
        self.assertTrue("active" in a5.data["efield"],
                        "No active field in Ascot5IO.")
        self.assertEqual(a5.data["efield"]["active"], a5.data["efield"][grp],
                         "Active group not properly set.")

        # Remove group
        a5.data["efield"][grp].destroy(repack=False)

        # Since it was the only group, the parent should have been removed.
        self.assertFalse("efield" in a5.data,
                        "Parent group not removed from Ascot5IO.")

        # Verify the parent was also removed from the HDF5.
        with h5py.File(self.testfilename, "r") as h5:
            self.assertFalse("efield" in h5,
                            "Parent group not removed from HDF5.")

        # Add three new groups (sleep between so that dates are not same)
        grp1 = a5.data.create_input("E_TC", ETC)
        time.sleep(1.0)
        grp2 = a5.data.create_input("E_TC", ETC)
        time.sleep(1.0)
        grp3 = a5.data.create_input("E_TC", ETC)

        # Groups should be ordered by date
        dates = a5.data["efield"].get_contents()[1]
        self.assertEqual(dates, sorted(dates)[::-1],
                         "Groups are not sorted by date.")

        # First group should be set as active
        self.assertEqual(a5.data["efield"]["active"], a5.data["efield"][grp1],
                         "Active group not properly set.")

        # Switch active
        a5.data["efield"][grp2].activate()
        self.assertEqual(a5.data["efield"]["active"], a5.data["efield"][grp2],
                         "Active group not properly set.")

        # Remove active group
        a5.data["efield"][grp2].destroy(repack=False)

        # Parent group and active field should still be present
        with h5py.File(self.testfilename, "r") as h5:
            self.assertTrue("efield" in h5,
                            "Parent group not found in HDF5.")
        self.assertTrue("efield" in a5.data,
                        "Parent group not found in Ascot5IO.")
        self.assertTrue("active" in a5.data["efield"],
                        "No active field in Ascot5IO.")

        # Group itself should have been removed
        self.assertFalse(grp2 in a5.data["efield"],
                        "Data group not removed from Ascot5IO.")
        with h5py.File(self.testfilename, "r") as h5:
            self.assertFalse(grp2 in h5["efield"],
                            "Data group not removed from HDF5.")

        # The most recent group should be active
        self.assertEqual(a5.data["efield"]["active"], a5.data["efield"][grp3],
                         "Active group not properly set.")

        # Remove parent
        a5.data["efield"].destroy(repack=False)

        # Parent group should have been removed now
        self.assertFalse("efield" in a5.data,
                        "Parent group not removed from Ascot5IO.")
        with h5py.File(self.testfilename, "r") as h5:
            self.assertFalse("efield" in h5,
                            "Parent group not removed from HDF5.")

    def test_metadata(self):
        """Test object metadata.
        """
        # Create group and store its type, QID, and date.
        a5 = Ascot(self.testfilename, create=True)
        ETC = {"exyz" : np.array([0,0,0])}
        date1 = datetime.datetime.strptime(str(datetime.datetime.now())[0:19],
                                           "%Y-%m-%d %H:%M:%S")
        grp = a5.data.create_input("E_TC", ETC)
        qid = grp.split("_")[-1]
        gtype = grp[:-11]
        date2 = datetime.datetime.strptime(str(datetime.datetime.now())[0:19],
                                           "%Y-%m-%d %H:%M:%S")

        # Set description
        desc = "Test"
        a5.data.efield.active.set_desc(desc)

        # Check that the values in HDF5 correspond to ones that were set.
        self.assertEqual(a5.data.efield.active.get_qid(), qid,
                         "QID invalid.")
        self.assertEqual(a5.data.efield.active.get_type(), gtype,
                         "Type invalid.")
        date = datetime.datetime.strptime(a5.data.efield.active.get_date(),
                                          "%Y-%m-%d %H:%M:%S")
        self.assertTrue(date >= date1 and date <=date2,
                         "Date invalid.")
        self.assertEqual(a5.data.efield.active.get_desc(), desc,
                         "Desc invalid.")

    def test_reference(self):
        """Test object referencing in treeview.
        """
        # Create object with multiple groups.
        a5 = Ascot(self.testfilename, create=True)
        ETC = {"exyz" : np.array([0,0,0])}
        grp1 = a5.data.create_input("E_TC", **ETC)
        time.sleep(1.0)
        grp2 = a5.data.create_input("E_TC", **ETC)
        time.sleep(1.0)
        grp3 = a5.data.create_input("E_TC", **ETC)

        # Test with parent group that dict and attribute references are equal
        self.assertEqual(a5.data.efield, a5.data["efield"],
                         "Referencing parent group with dict and attr failed.")

        # Reference by name
        qid   = a5.data.efield[grp1].get_qid()
        gtype = a5.data.efield[grp1].get_type()
        self.assertEqual(grp1, gtype + "_" + qid,
                         "Reference by name failed.")

        # Reference by QID
        self.assertEqual(a5.data.efield[grp1], a5.data.efield["q"+qid],
                         "Reference by QID failed.")

        # Reference by tag: same tags should have running index from newest
        self.assertEqual(a5.data.efield[grp3], a5.data.efield["TAG_0"],
                         "Reference by tag failed.")
        self.assertEqual(a5.data.efield[grp2], a5.data.efield["TAG_1"],
                         "Reference by tag failed.")
        self.assertEqual(a5.data.efield[grp1], a5.data.efield["TAG_2"],
                         "Reference by tag failed.")

        # Reference by tag: same tag running index should update dynamically
        a5.data.efield[grp2].set_desc("test test")
        self.assertEqual(a5.data.efield[grp3], a5.data.efield["TAG_0"],
                         "Reference by tag failed.")
        self.assertEqual(a5.data.efield[grp1], a5.data.efield["TAG_1"],
                         "Reference by tag failed.")

        # Reference by tag: tag is the first word and on uppercase
        self.assertEqual(a5.data.efield[grp2], a5.data.efield["TEST"],
                         "Reference by tag failed.")

        # Reference by tag: special chars omitted
        a5.data.efield[grp2].set_desc("N1C3T^GBA_T")
        self.assertFalse("TEST" in a5.data.efield,
                         "Reference by tag failed.")
        self.assertEqual(a5.data.efield[grp2], a5.data.efield["N1C3TGBAT"],
                         "Reference by tag failed.")

        # Reference by tag: no tag reverts to default and if first char is num.
        a5.data.efield[grp2].set_desc("")
        self.assertEqual(a5.data.efield[grp2], a5.data.efield["TAG_1"],
                         "Reference by tag failed.")
        a5.data.efield[grp2].set_desc("1TAGGY")
        self.assertEqual(a5.data.efield[grp2], a5.data.efield["TAG_1"],
                         "Reference by tag failed.")

    def test_resultnode(self):
        """Test result nodes.
        """
        # Create file and two inputs
        a5 = Ascot(self.testfilename, create=True)
        ETC = {"exyz" : np.array([0,0,0])}
        grp1 = a5.data.create_input("E_TC", ETC)
        time.sleep(1.0)
        grp2 = a5.data.create_input("E_TC", ETC)

        # Create two runs; one for each input
        qid1 = a5.data.efield[grp1].get_qid()
        qid2 = a5.data.efield[grp2].get_qid()
        with h5py.File(self.testfilename, "a") as h5:
            group = fileapi.add_group(h5, "results", "run", desc="RUN1")
            group.attrs["qid_efield"] = np.bytes_(qid1)
            time.sleep(1.0)
            group = fileapi.add_group(h5, "results", "run", desc="RUN2")
            group.attrs["qid_efield"] = np.bytes_(qid2)

        a5 = Ascot(self.testfilename)
        run1 = a5.data["RUN1"].get_qid()
        run2 = a5.data["RUN2"].get_qid()

        # Test print functions (that they don't raise errors)
        a5.data.efield.ls()
        a5.data.active.ls()
        a5.data.ls()

        # Run-to-input reference
        self.assertEqual(a5.data["RUN1"].efield.get_qid(), qid1,
                         "Run does not reference input properly.")
        self.assertEqual(a5.data["RUN2"].efield.get_qid(), qid2,
                         "Run does not reference input properly.")

        # Input-to-run reference
        self.assertEqual(a5.data.get_runs(qid1)[0], run1,
                         "Failed to find the run where input was used.")
        self.assertEqual(a5.data.get_runs(qid2)[0], run2,
                         "Failed to find the run where input was used.")

        # One cannot remove input that is used by a run
        with self.assertRaises(AscotIOException,
                               msg="Input was incorrectly removed."):
            a5.data["efield"][grp1].destroy(repack=False)

        # Removing one run should preserve results group
        a5.data["q"+run1].destroy(repack=False)
        self.assertFalse(("q"+run1) in a5.data,
                        "Run group not removed in Ascot5IO.")
        with h5py.File(self.testfilename, "r") as h5:
            self.assertTrue("results" in h5,
                            "Results not found in HDF5.")
            self.assertFalse(run1 in h5["results"],
                            "Run not removed in HDF5.")

        # Removing both runs removes the group as well
        a5.data["q"+run2].destroy(repack=False)
        self.assertFalse("results" in a5.data,
                        "Results not removed in Ascot5IO.")
        with h5py.File(self.testfilename, "r") as h5:
            self.assertFalse("results" in h5,
                            "Results not removed in HDF5.")

        # Create a new run and test the remove all results method
        with h5py.File(self.testfilename, "a") as h5:
            group = fileapi.add_group(h5, "results", "run", desc="RUN1")
            group.attrs["qid_efield"] = np.bytes_(qid1)

        a5.data.destroy(repack=False)
        self.assertFalse("results" in a5.data,
                        "Results not removed in Ascot5IO.")
        with h5py.File(self.testfilename, "r") as h5:
            self.assertFalse("results" in h5,
                            "Results not removed in HDF5.")

    def test_wall_start_contact(self):
        """Accelerated and full searches include the same segment endpoints."""
        import ctypes
        from a5py.ascotpy import ascot2py as a5
        x = np.array([1., 1., 1.])
        y = np.array([-1., 2., -1.])
        z = np.array([-1., -1., 2.])
        flag = np.zeros(1, dtype=np.int32)
        pointer = ctypes.POINTER(ctypes.c_double)
        wall = a5.wall_3d_data()
        self.assertEqual(a5.wall_3d_init(ctypes.byref(wall), 1,
            x.ctypes.data_as(pointer), y.ctypes.data_as(pointer),
            z.ctypes.data_as(pointer),
            flag.ctypes.data_as(ctypes.POINTER(ctypes.c_int))), 0)
        try:
            for search in [a5.wall_3d_hit_wall, a5.wall_3d_hit_wall_full]:
                fraction = ctypes.c_double(-1.)
                tile = search(1., 0., 0., 1.5, 0., 0., ctypes.byref(wall),
                              ctypes.byref(fraction))
                self.assertEqual(tile, 1)
                self.assertEqual(fraction.value, 0.)
        finally:
            a5.wall_3d_free(ctypes.byref(wall))

    def test_wall_small_facet(self):
        """A facet with 30 micrometre edges is hit like a large one."""
        import ctypes
        from a5py.ascotpy import ascot2py as a5
        x = np.array([1., 1., 1.])
        y = np.array([-1e-5, 2e-5, -1e-5])
        z = np.array([-1e-5, -1e-5, 2e-5])
        flag = np.zeros(1, dtype=np.int32)
        pointer = ctypes.POINTER(ctypes.c_double)
        wall = a5.wall_3d_data()
        self.assertEqual(a5.wall_3d_init(ctypes.byref(wall), 1,
            x.ctypes.data_as(pointer), y.ctypes.data_as(pointer),
            z.ctypes.data_as(pointer),
            flag.ctypes.data_as(ctypes.POINTER(ctypes.c_int))), 0)
        try:
            for search in [a5.wall_3d_hit_wall, a5.wall_3d_hit_wall_full]:
                fraction = ctypes.c_double(-1.)
                tile = search(1. - 1e-5, 0., 0., 1. + 1e-5, 0., 0.,
                              ctypes.byref(wall), ctypes.byref(fraction))
                self.assertEqual(tile, 1)
                self.assertAlmostEqual(fraction.value, 0.5, places=9)
        finally:
            a5.wall_3d_free(ctypes.byref(wall))

    def test_endcond(self):
        """Test end conditions are parsed properly
        """
        self.assertTrue(State.endcond_check(0x2, "aborted"),
                        "Endcond did not match its binary repr.")
        self.assertFalse(State.endcond_check(0x2, "none"),
                         "Endcond matched wrong binary repr.")
        self.assertFalse(State.endcond_check(0x2, "aborted none"),
                         "Endcond AND operation failed.")
        self.assertFalse(State.endcond_check(0x2, "not aborted"),
                         "Endcond NOT operation failed.")
        self.assertTrue(State.endcond_check(0x2, "aborted not none"),
                        "Endcond AND NOT operation failed.")
        self.assertTrue(State.endcond_check(0x2 | 0x4, "aborted"),
                        "Endcond failed when multiple end conditions active.")
        with self.assertRaises(
                ValueError,
                msg="Failed to raise exception when endcond unknown"):
            State.endcond_check(0x2 | 0x4, "vanished")

    def test_endcond_aborted(self):
        """Test aborted markers keep the ABORTED flag when the state is read
        """
        raw = {"ids": unyt.unyt_array([1, 2, 3, 4], "1"),
               "endcond": unyt.unyt_array([0x20, 0x0, 0x1, 0x4], "1"),
               "errormsg": unyt.unyt_array([0, 3, 3, 0], "1")}
        endcond = State._getactual("gc", lambda q: raw.get(q), None,
                                   "endcond")[0]
        self.assertEqual(State.endcond_tostring(endcond[0]), "RHOMAX")
        self.assertEqual(State.endcond_tostring(endcond[1]), "ABORTED")
        self.assertEqual(State.endcond_tostring(endcond[2]),
                         "ABORTED and TLIM")
        self.assertEqual(State.endcond_tostring(endcond[3]), "THERMAL")

    def test_1ds_effective_radius(self):
        """Evaluate the same potential gradient from native and ASCOT4 data."""
        with tempfile.TemporaryDirectory() as directory:
            a5 = Ascot(str(Path(directory)/"radial.h5"), create=True)
            r_axis = 4.0
            psi = np.broadcast_to(
                np.linspace(0, 2, 5)[:, None], (5, 3)).copy()
            a5.data.create_input(
                "B_2DS", rmin=r_axis, rmax=r_axis+2, nr=5, zmin=-1,
                zmax=1, nz=3, axisr=r_axis, axisz=0, psi=psi, psi0=0,
                psi1=1, br=np.zeros_like(psi), bphi=2*np.ones_like(psi),
                bz=np.zeros_like(psi), activate=True)

            reff = 2.0
            rho_grid = np.linspace(0, 1, 3)
            grad = 100 + 100*rho_grid
            native = a5.data.create_input(
                "E_1DS", nrho=3, rhomin=0, rhomax=1, dvdrho=grad,
                reff=reff)
            legacy_path = Path(directory)/"input.erad"
            np.savetxt(legacy_path, np.column_stack((rho_grid, reff*grad)),
                       header="dV/drho [V]\n3", comments="")
            legacy = a5.data.create_input(
                "ascot4_erad", fn=str(legacy_path), reff=reff)

            # The synthetic flux gives rho = sqrt(R - R_axis) in SI units.
            rho = np.array([0.25, 0.75, 1.25])
            r = (r_axis + rho**2)*unyt.m
            expected = np.array([-500, -700/3, 0.0])
            for label, group in (("ASCOT5", native), ("ASCOT4", legacy)):
                with self.subTest(input=label):
                    a5.input_init(bfield=True, efield=group.split("_")[-1])
                    try:
                        er, ephi, ez = a5.input_eval(
                            r, 0*unyt.deg, 0*unyt.m, 0*unyt.s,
                            "er", "ephi", "ez")
                        np.testing.assert_allclose(er.to_value("V/m"), expected,
                                                   rtol=1e-12, atol=1e-12)
                        np.testing.assert_array_equal(ephi.to_value("V/m"), 0)
                        np.testing.assert_array_equal(ez.to_value("V/m"), 0)
                    finally:
                        a5.input_free()

    def test_inputs(self):
        inputs = {
            "bfield"  : ["B_TC", "B_GS", "B_2DS", "B_3DS", "B_STS",],
            "efield"  : ["E_TC", "E_1DS"],
                         #"E_3D", "E_3DS", "E_3DST",],
            "marker"  : ["prt", "gc", "fl",],
            "wall"    : ["wall_2D", "wall_3D",],
            "plasma"  : ["plasma_1D", "plasma_1DS", "plasma_1Dt"],
            "neutral" : ["N0_1D", "N0_3D",],
            "boozer"  : ["Boozer",],
            "mhd"     : ["MHD_STAT", "MHD_NONSTAT",],
            "asigma"  : ["asigma_loc"],
            "options" : ["opt",],
            #"nbi"     : ["NBI",],
            }
        a5 = Ascot(self.testfilename, create=True)
        for parent, inp in inputs.items():
            for grp in inp:
                a5.data.create_input(grp, desc="DUMMY")

                a5.data.create_input(grp, desc="DUMMY2")
                data = a5.data[parent].DUMMY2.read()
                a5.data[parent].DUMMY.destroy()
                a5.data[parent].DUMMY2.destroy()

                if parent not in ["marker", "options"]:
                    a5.input_init(**{parent:data})
                    a5.input_free()

    def tearDown(self):
        """Remove the file used in testing.
        """
        subprocess.run(["rm", "-f", self.testfilename],
                       stdout=subprocess.DEVNULL)

@unittest.skipUnless(os.environ.get("ASCOT_MPI_EXECUTABLE"),
                     "Set ASCOT_MPI_EXECUTABLE to an MPI-enabled ascot5_main")
class TestMPIOrbit(unittest.TestCase):
    """Exercise MPI gathering through the executable and the HDF5 readers.

    Run with ASCOT_MPI_EXECUTABLE=/path/to/ascot5_main python unittests.py
    TestMPIOrbit, inside an allocation with at least four MPI slots.
    """

    def test_gather(self):
        """Uneven partitions must preserve every marker's orbit and endstate."""
        from a5py.ascot5io.options import Opt

        executable = str(Path(os.environ["ASCOT_MPI_EXECUTABLE"]).resolve())
        env = dict(os.environ, OMP_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="ascot-mpi-", dir=".") as directory:
            directory = Path(directory)
            source = directory / "input.h5"
            a5 = Ascot(str(source), create=True)
            a5.data.create_input("bfield analytical iter circular", splines=False)
            a5.data.create_input("wall rectangular")
            a5.data.create_input("plasma flat")
            for name in ("E_TC", "N0_3D", "Boozer", "MHD_STAT", "asigma_loc"):
                a5.data.create_input(name)
            mrk = Marker.generate("gc", n=7, species="alpha")
            mrk["energy"][:] = 5e4
            mrk["r"][:] = np.linspace(7.1, 7.7, 7)
            mrk["phi"][:] = 45
            mrk["pitch"][:] = np.linspace(-0.9, 0.9, 7)
            mrk["weight"][:] = np.arange(1, 8)
            a5.data.create_input("gc", **mrk)
            opt = Opt.get_default()
            opt.update({"SIM_MODE": 2, "ENABLE_ADAPTIVE": 0,
                        "FIXEDSTEP_USE_USERDEFINED": 1,
                        "FIXEDSTEP_USERDEFINED": 1e-9,
                        "ENABLE_ORBIT_FOLLOWING": 1, "ENDCOND_SIMTIMELIM": 1,
                        "ENDCOND_LIM_SIMTIME": 2e-8, "ENABLE_ORBITWRITE": 1,
                        "ORBITWRITE_MODE": 1, "ORBITWRITE_INTERVAL": 1e-9,
                        "ORBITWRITE_NPOINT": 32, "ENABLE_DIST_5D": 1,
                        "DIST_NBIN_R": 2, "DIST_NBIN_Z": 2,
                        "DIST_NBIN_PPA": 4, "DIST_NBIN_PPE": 2})
            a5.data.create_input("opt", **opt)
            outputs = {}
            for ranks in (1, 2, 4):
                filename = directory / ("ranks%d.h5" % ranks)
                shutil.copyfile(source, filename)
                result = subprocess.run(
                    ["mpiexec", "-n", str(ranks), executable,
                     "--in=" + str(filename)], env=env, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    timeout=120)
                (directory / ("ranks%d.log" % ranks)).write_text(result.stdout)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn("rank 0, size %d" % ranks, result.stdout)
                run = Ascot(str(filename)).data.active
                with h5py.File(filename, "r") as h5:
                    group = h5["results/run_" + run.get_qid()]
                    raw = {name: {key: value[:].ravel()
                                  for key, value in group[name].items()}
                           for name in ("orbit", "inistate", "endstate")}
                for name, values in raw.items():
                    order = np.lexsort((values["mileage"], values["ids"]))
                    raw[name] = {key: value[order]
                                 for key, value in values.items()
                                 if key != "cputime"}
                dist = run.getdist("5d")
                moments = run.getdist_moments(dist, "density", "energydensity")
                raw["dist"] = {"histogram": dist.histogram().v,
                               "density": moments.ordinate("density").v,
                               "energydensity":
                                   moments.ordinate("energydensity").v}
                outputs[ranks] = raw
                endcond = run.getstate("endcond", state="end")
                self.assertEqual(len(endcond), 7)
                self.assertTrue(all(State.endcond_check(int(ec),
                                                       "TLIM NOT ABORTED")
                                    for ec in endcond))
                np.testing.assert_allclose(
                    dist.histogram().sum().v,
                    np.sum(mrk["weight"]) * opt["ENDCOND_LIM_SIMTIME"],
                    rtol=5e-14, atol=0)
                with self.subTest(ranks=ranks):
                    np.testing.assert_array_equal(
                        np.unique(raw["orbit"]["ids"]), mrk["ids"])
                    for mid in mrk["ids"]:
                        mileage, radius = run.getorbit("mileage", "r", ids=mid)
                        self.assertEqual(len(mileage), 22)
                        self.assertLess(len(mileage), opt["ORBITWRITE_NPOINT"])
                        self.assertEqual(mileage[0].to("s").v, 0)
                        # The fixed-step end condition tests time > limit.
                        np.testing.assert_allclose(
                            mileage.to("s").v, np.arange(22) * 1e-9,
                            rtol=5e-14, atol=0)
                        np.testing.assert_array_equal(
                            radius.to("m").v,
                            raw["orbit"]["r"][raw["orbit"]["ids"] == mid])
                    for values in raw.values():
                        for value in values.values():
                            self.assertTrue(np.isfinite(value).all())
                    if ranks == 1:
                        continue
                    for name, values in raw.items():
                        self.assertEqual(values.keys(), outputs[1][name].keys())
                        for key, value in values.items():
                            if name == "dist":
                                np.testing.assert_allclose(
                                    value, outputs[1][name][key],
                                    rtol=5e-14, atol=0, err_msg=key)
                            else:
                                np.testing.assert_array_equal(
                                    value, outputs[1][name][key], err_msg=key)


class TestVmecField(unittest.TestCase):
    """Test the VMEC field template on a synthetic rotating ellipse.
    """

    def setUp(self):
        self.testfilename = "unittest.h5"
        self.woutfilename = "unittest_wout{}.nc"

    def writewout(self, phiedge):
        """Write a five-period rotating ellipse in the VMEC wout format.

        Returns the file name, which differs between the flux signs.
        """
        import netCDF4
        ns, nfp = 41, 5
        s  = np.linspace(0, 1, ns)
        sh = np.append(0, (np.arange(1, ns) - 0.5) / (ns - 1))
        xm = np.array([0, 1, 1, 2])
        xn = np.array([0, 0, nfp, 0])
        rmnc = np.column_stack(
            [10 + 0.05*s, np.sqrt(s), 0.2*np.sqrt(s), 0.05*s])
        zmns = np.column_stack(
            [0*s, np.sqrt(s), -0.2*np.sqrt(s), 0.05*s])
        bsupumnc = np.column_stack(
            [0.2 + 0.05*sh, 0.02*np.sqrt(sh), 0*sh, 0*sh])
        bsupvmnc = np.column_stack(
            [0.5 + 0*sh, -0.05*np.sqrt(sh), 0.01*np.sqrt(sh), 0*sh])
        bsupumnc[0,:] = 0
        bsupvmnc[0,:] = 0
        fn = self.woutfilename.format("p" if phiedge > 0 else "n")
        with netCDF4.Dataset(fn, "w") as f:
            f.createDimension("radius", ns)
            f.createDimension("mn_mode", xm.size)
            f.createDimension("mn_mode_nyq", xm.size)
            for name, dims, val in [
                    ("xm", ("mn_mode",), xm), ("xn", ("mn_mode",), xn),
                    ("xm_nyq", ("mn_mode_nyq",), xm),
                    ("xn_nyq", ("mn_mode_nyq",), xn),
                    ("phi", ("radius",), phiedge * s),
                    ("rmnc", ("radius", "mn_mode"), rmnc),
                    ("zmns", ("radius", "mn_mode"), zmns),
                    ("bsupumnc", ("radius", "mn_mode_nyq"), bsupumnc),
                    ("bsupvmnc", ("radius", "mn_mode_nyq"), bsupvmnc)]:
                f.createVariable(name, "f8", dims)[:] = val
        return fn

    def test_psipad(self):
        """Test psi0 is padded away from psi1 for either sign of the flux
        """
        for phiedge in [2.0, -2.0]:
            wout = self.writewout(phiedge)
            for psipad in [1e-3, -1e-3]:
                with self.subTest(phiedge=phiedge, psipad=psipad):
                    subprocess.run(["rm", "-f", self.testfilename])
                    a5 = Ascot(self.testfilename, create=True)
                    a5.data.create_input(
                        "vmec_sts", ncfile=wout, phimin=0,
                        phimax=72, nphi=8, ntheta=60, nr=40, nz=40,
                        psipad=psipad, activate=True)
                    bdata = a5.data.bfield.active.read()
                    a5.input_init(bfield=True)
                    try:
                        rho = a5.input_eval(
                            bdata["axisr"][0]*unyt.m, 0*unyt.rad,
                            bdata["axisz"][0]*unyt.m, 0*unyt.s, "rho")
                    finally:
                        a5.input_free()
                    self.assertTrue(np.all(np.isfinite(rho)),
                                    "rho undefined on the magnetic axis")
                    self.assertAlmostEqual(
                        bdata["psi0"].ravel()[0], -np.sign(phiedge) * 1e-3)

    def test_near_axis_flux(self):
        """Near-axis seeds must recover flux through the runtime interpolator.
        """
        wout = self.writewout(-2.0)
        a5 = Ascot(self.testfilename, create=True)
        a5.data.create_input(
            "vmec_sts", ncfile=wout, phimin=0, phimax=72, nphi=8,
            ntheta=120, nr=81, nz=81, psipad=1e-3, activate=True)
        s, u = np.meshgrid(np.array([1e-5, 1e-4, 4e-4, 1e-3]),
                           np.linspace(0, 2*np.pi, 32, endpoint=False))
        s, u = s.ravel(), u.ravel()
        r = 10 + 0.05*s + 1.2*np.sqrt(s)*np.cos(u) + 0.05*s*np.cos(2*u)
        z = 0.8*np.sqrt(s)*np.sin(u) + 0.05*s*np.sin(2*u)
        a5.input_init(bfield=True)
        try:
            rho = a5.input_eval(r*unyt.m, 0*unyt.rad, z*unyt.m,
                                0*unyt.s, "rho").v
        finally:
            a5.input_free()
        expected = (2*s + 1e-3) / (2 + 1e-3)
        self.assertTrue(np.all(np.isfinite(rho)), "flux undefined near axis")
        self.assertLess(np.max(np.abs(rho**2 - expected)), 1e-4,
                        "near-axis points received exterior flux labels")

    def test_lcfs_grid_envelope(self):
        """The cylindrical grid must include LCFS extrema between samples.
        """
        import netCDF4
        wout = self.writewout(-2.0)
        a5 = Ascot(self.testfilename, create=True)
        a5.data.create_input("vmec_sts", ncfile=wout, phimin=0, phimax=72,
                             nphi=24, ntheta=120, nr=60, nz=60, activate=True)
        with netCDF4.Dataset(wout) as f:
            m, n = np.array(f["xm"][:]), np.array(f["xn"][:])
            rc, zc = np.array(f["rmnc"][-1]), np.array(f["zmns"][-1])
        u, v = np.meshgrid(np.linspace(0, 2*np.pi, 361),
                           np.linspace(0, 2*np.pi/5, 37, endpoint=False))
        u, v = u.ravel(), v.ravel()
        phase = u[:,None]*m-v[:,None]*n
        r, z = np.cos(phase)@rc, np.sin(phase)@zc
        a5.input_init(bfield=True)
        try:
            br, bp, bz, rho = a5.input_eval(
                r*unyt.m, v*unyt.rad, z*unyt.m, 0*unyt.s,
                "br", "bphi", "bz", "rho")
            for value in (br, bp, bz, rho):
                self.assertTrue(np.isfinite(value).all(),
                                "LCFS lies outside the field grid")
            self.assertLess(np.max(abs(rho.v-1)), 1e-3)
        finally:
            a5.input_free()

    def test_field(self):
        """Test B and rho near and outside the LCFS against the VMEC sums
        """
        import netCDF4
        wout = self.writewout(-2.0)
        a5 = Ascot(self.testfilename, create=True)
        a5.data.create_input(
            "vmec_sts", ncfile=wout, phimin=0, phimax=72, nphi=18,
            ntheta=120, nr=50, nz=50, activate=True)
        with netCDF4.Dataset(wout) as f:
            var = lambda key: np.array(f[key][:])
            xm, xn, rmnc, zmns = var("xm"), var("xn"), var("rmnc"), var("zmns")
            bu, bv = var("bsupumnc"), var("bsupvmnc")
        ns = rmnc.shape[0]

        def radial(c, s, half):
            """Linear interpolation in s, extended beyond the last surface.
            """
            x = s * (ns - 1) + (0.5 if half else 0)
            i = np.clip(np.floor(x).astype(int), 1 if half else 0, ns - 2)
            return c[i] * (i + 1 - x)[:, None] + c[i+1] * (x - i)[:, None]

        rng = np.random.default_rng(0)
        a5.input_init(bfield=True)
        try:
            for s in [0.95, 0.99, 1.02]:
                u = rng.uniform(0, 2*np.pi, 200)
                v = rng.uniform(0, 2*np.pi, 200)
                sv = np.full(u.shape, s)
                cos, sin = np.cos(u[:,None]*xm - v[:,None]*xn), \
                    np.sin(u[:,None]*xm - v[:,None]*xn)
                rc, zc = radial(rmnc, sv, False), radial(zmns, sv, False)
                r, z = np.sum(rc*cos, 1), np.sum(zc*sin, 1)
                bsupu = np.sum(radial(bu, sv, True)*cos, 1)
                bsupv = np.sum(radial(bv, sv, True)*cos, 1)
                b = np.array([
                    bsupu * np.sum(-xm*rc*sin, 1) + bsupv * np.sum(xn*rc*sin, 1),
                    bsupv * r,
                    bsupu * np.sum(xm*zc*cos, 1) - bsupv * np.sum(xn*zc*cos, 1)])
                out = a5.input_eval(r*unyt.m, v*unyt.rad, z*unyt.m, 0*unyt.s,
                                    "br", "bphi", "bz", "rho")
                err = np.linalg.norm(np.array([o.v for o in out[:3]]) - b,
                                     axis=0) / np.linalg.norm(b, axis=0)
                # Points beyond the LCFS may lie outside the grid
                ingrid = np.isfinite(err)
                with self.subTest(s=s):
                    self.assertGreater(np.mean(ingrid), 0.5)
                    self.assertLess(np.max(err[ingrid]), 1e-4,
                                    "B differs from VMEC")
                    self.assertLess(
                        np.max(np.abs(out[3].v[ingrid] - np.sqrt(s))), 1e-3,
                        "rho differs from sqrt(s)")
        finally:
            a5.input_free()

    def tearDown(self):
        """Remove the files used in testing.
        """
        subprocess.run(["rm", "-f", self.testfilename,
                        self.woutfilename.format("p"),
                        self.woutfilename.format("n")],
                       stdout=subprocess.DEVNULL)

class TestWallEndState(unittest.TestCase):
    """Wall records must use the intersection geometry and elapsed time."""

    def test_axisymmetric_hit_and_elapsed_time(self):
        import ctypes
        from a5py.ascotpy import ascot2py

        sim = ascot2py.sim_data()
        sim.endcond_active = ascot2py.endcond_wall
        sim.wall_data.type = ascot2py.wall_type_2D
        r = (ctypes.c_double * 4)(0, 1, 1, 0)
        z = (ctypes.c_double * 4)(-2, -2, 2, 2)
        flag = (ctypes.c_int * 4)(1, 1, 1, 1)
        self.assertEqual(ascot2py.wall_2d_init(
            ctypes.byref(sim.wall_data.w2d), 4, r, z, flag), 0)
        r0, r1 = np.hypot(.5, -.25), np.hypot(1.5, .75)
        w = (1-r0)/(r1-r0)
        phi = np.arctan2(-.25, .5) + w*(np.arctan2(.75, 1.5)-np.arctan2(-.25, .5))
        try:
            self.check_hit(sim, [np.cos(phi), np.sin(phi), 0], w)
        finally:
            ascot2py.wall_2d_free(ctypes.byref(sim.wall_data.w2d))

    def test_cartesian_hit_and_elapsed_time(self):
        import ctypes
        from a5py.ascotpy import ascot2py

        sim = ascot2py.sim_data()
        sim.endcond_active = ascot2py.endcond_wall
        sim.wall_data.type = ascot2py.wall_type_3D
        x = (ctypes.c_double * 3)(1, 1, 1)
        y = (ctypes.c_double * 3)(-2, 2, 0)
        z = (ctypes.c_double * 3)(-2, -2, 2)
        flag = (ctypes.c_int * 1)(1)
        self.assertEqual(ascot2py.wall_3d_init(
            ctypes.byref(sim.wall_data.w3d), 1, x, y, z, flag), 0)
        try:
            self.check_hit(sim, [1, .25, 0], .5)
        finally:
            ascot2py.wall_3d_free(ctypes.byref(sim.wall_data.w3d))

    def test_wall_and_time_limit_in_one_step(self):
        """The earlier of a wall crossing and the time or mileage limit ends the marker."""
        import ctypes
        from a5py.ascotpy import ascot2py

        sim = ascot2py.sim_data()
        sim.endcond_active = ascot2py.endcond_wall | ascot2py.endcond_tlim
        sim.wall_data.type = ascot2py.wall_type_3D
        x = (ctypes.c_double * 3)(1, 1, 1)
        y = (ctypes.c_double * 3)(-2, 2, 0)
        z = (ctypes.c_double * 3)(-2, -2, 2)
        flag = (ctypes.c_int * 1)(1)
        self.assertEqual(ascot2py.wall_3d_init(
            ctypes.byref(sim.wall_data.w3d), 1, x, y, z, flag), 0)
        # The step runs from t = 2 to 4 and mileage 10 to 12; it crosses the wall
        # halfway, at t = 3 and mileage 11.
        cases = [(3.5, 100., ascot2py.endcond_wall),
                 (100., 11.5, ascot2py.endcond_wall),
                 (2.5, 100., ascot2py.endcond_tlim),
                 (100., 10.5, ascot2py.endcond_tlim)]
        try:
            for kind in ["fo", "gc"]:
                for tlim, mlim, expected in cases:
                    with self.subTest(kind=kind, tlim=tlim, mlim=mlim):
                        sim.endcond_lim_simtime = tlim
                        sim.endcond_max_mileage = mlim
                        states = [getattr(ascot2py, "particle_simd_"+kind)()
                                  for _ in range(2)]
                        for q in states:
                            getattr(ascot2py, "particle_allocate_"+kind)(
                                ctypes.byref(q), 1)
                            for name, _ in q._fields_:
                                if name != "n_mrk":
                                    getattr(q, name)[0] = 0
                            q.running[0] = 1
                        initial, final = states
                        try:
                            for q, xx, yy in [(initial, .5, -.25), (final, 1.5, .75)]:
                                q.r[0], q.phi[0] = np.hypot(xx, yy), np.arctan2(yy, xx)
                            initial.time[0], final.time[0] = 2, 4
                            initial.mileage[0], final.mileage[0] = 10, 12
                            getattr(ascot2py, "endcond_check_"+kind)(
                                ctypes.byref(final), ctypes.byref(initial),
                                ctypes.byref(sim))
                            self.assertEqual(final.endcond[0], expected)
                            self.assertEqual(final.running[0], 0)
                            if expected == ascot2py.endcond_wall:
                                self.assertGreater(final.walltile[0], 0)
                            else:
                                self.assertEqual(final.walltile[0], 0)
                                self.assertEqual(final.time[0], 4)
                        finally:
                            for q in states:
                                for name, _ in q._fields_:
                                    if name != "n_mrk":
                                        ascot2py.libascot_deallocate(getattr(q, name))
        finally:
            ascot2py.wall_3d_free(ctypes.byref(sim.wall_data.w3d))

    def check_hit(self, sim, expected, w):
        import ctypes
        from a5py.ascotpy import ascot2py

        for kind in ["fo", "gc"]:
            for reverse in [False, True]:
                with self.subTest(kind=kind, reverse=reverse):
                    states = [getattr(ascot2py, "particle_simd_"+kind)()
                              for _ in range(2)]
                    for p in states:
                        getattr(ascot2py, "particle_allocate_"+kind)(
                            ctypes.byref(p), 1)
                        for name, _ in p._fields_:
                            if name != "n_mrk":
                                getattr(p, name)[0] = 0
                        p.running[0] = 1
                    initial, final = states
                    try:
                        for p, xx, yy in [(initial, .5, -.25), (final, 1.5, .75)]:
                            p.r[0], p.phi[0] = np.hypot(xx, yy), np.arctan2(yy, xx)
                        initial.time[0], final.time[0] = (4, 2) if reverse else (2, 4)
                        initial.mileage[0], final.mileage[0] = 10, 12
                        initial.theta[0], final.theta[0] = 6, 8
                        getattr(ascot2py, "endcond_check_"+kind)(
                            ctypes.byref(final), ctypes.byref(initial), ctypes.byref(sim))
                        self.assertGreater(final.walltile[0], 0)
                        self.assertEqual(final.endcond[0], ascot2py.endcond_wall)
                        self.assertEqual(final.running[0], 0)
                        np.testing.assert_allclose(
                            [final.r[0]*np.cos(final.phi[0]),
                             final.r[0]*np.sin(final.phi[0]), final.z[0]],
                            expected, rtol=0, atol=1e-14)
                        expected_time = 4-2*w if reverse else 2+2*w
                        self.assertAlmostEqual(final.time[0], expected_time, places=14)
                        self.assertAlmostEqual(final.mileage[0], 10+2*w, places=14)
                        self.assertAlmostEqual(final.theta[0], 6+2*w, places=14)
                    finally:
                        for p in states:
                            for name, _ in p._fields_:
                                if name != "n_mrk":
                                    ascot2py.libascot_deallocate(getattr(p, name))


class TestAscot(unittest.TestCase):
    """Class for testing :class:`Ascot` object.
    """

    @classmethod
    def setUpClass(cls):
        """Create and run a test case.

        Assumes ascot5_main is located in the same folder.
        """
        super(TestAscot, cls).setUpClass()
        a5 = Ascot("unittest.h5", create=True)
        a5.data.create_input("options tutorial")
        a5.data.create_input("bfield analytical iter circular", splines=False)
        a5.data.create_input("wall rectangular")
        a5.data.create_input("plasma flat")

        from a5py.ascot5io.marker import Marker
        mrk = Marker.generate("gc", n=100, species="alpha")
        mrk["energy"][:] = 3.5e6
        #mrk["pitch"][:]  = 0.99 - 1.98 * np.random.rand(100,)
        mrk["pitch"][:]  = -0.99 - 0 * np.random.rand(100,)
        mrk["r"][:]      = np.linspace(6.2, 8.2, 100)
        a5.data.create_input("gc", **mrk)
        a5.data.create_input("E_TC", exyz=np.array([0,0,0]))
        a5.data.create_input("E_TC", exyz=np.array([0,0,0]), desc="UNUSED")

        a5.data.create_input("N0_3D")
        a5.data.create_input("Boozer")
        a5.data.create_input("MHD_STAT")
        a5.data.create_input("asigma_loc")

        name = a5.data.options.active.new(
            ENDCOND_MAX_MILEAGE=0.5e-4, DIST_MIN_CHARGE=1.5,
            DIST_MAX_CHARGE=2.5, DIST_NBIN_PPE=10, DIST_NBIN_PPA=20,
            DIST_NBIN_PHI=3, DIST_NBIN_R=10, DIST_NBIN_Z=10, DIST_NBIN_RHO=10,
            desc="Fast")
        a5.data.options[name].activate()

        subprocess.run(["./../../build/ascot5_main", "--in=unittest.h5"],
                       stdout=subprocess.DEVNULL)

    @classmethod
    def tearDownClass(cls):
        super(TestAscot, cls).tearDownClass()
        subprocess.run(["rm", "-f", "unittest.h5"])

    def test_gc_error_toroidal_turns(self):
        """A toroidal turn count must not change an axisymmetric error estimate."""
        import ctypes
        from a5py.ascotpy import ascot2py

        a5 = Ascot("unittest.h5")
        a5.data.active.efield.activate()
        step = ascot2py._libraries["libascot.so"].step_gc_cashkarp
        step.argtypes = [ctypes.POINTER(ascot2py.particle_simd_gc),
                         ctypes.POINTER(ctypes.c_double),
                         ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                         ctypes.POINTER(ascot2py.B_field_data),
                         ctypes.POINTER(ascot2py.E_field_data), ctypes.c_int]
        mrk = Marker.generate("gc", n=1, species="alpha")
        mrk["r"][:] = 7.6
        mrk["phi"][:] = 0
        mrk["energy"][:] = 3.5e6
        mrk["pitch"][:] = 0.9
        p = ascot2py.particle_simd_gc()
        ascot2py.particle_allocate_gc(ctypes.byref(p), 1)
        try:
            a5.simulation_initinputs()
            a5.simulation_initmarkers(**mrk)
            for dt in [1e-7, 1e-8, 1e-9]:
                suggestions = []
                states = []
                for phi in [0, 2*np.pi*16384]:
                    initial = a5._inistate[0]
                    initial.phi = phi
                    err = ascot2py.particle_state_to_gc(
                        ctypes.byref(initial), 0, ctypes.byref(p), 0,
                        ctypes.byref(a5._sim.B_data))
                    self.assertEqual(err, 0)
                    h = (ctypes.c_double * 1)(dt)
                    hnext = (ctypes.c_double * 1)()
                    step(ctypes.byref(p), h, hnext, 1e-10,
                         ctypes.byref(a5._sim.B_data),
                         ctypes.byref(a5._sim.E_data), 0)
                    self.assertEqual(p.err[0], 0)
                    suggestions.append(hnext[0])
                    states.append([p.r[0], p.z[0], p.ppar[0], p.mu[0]])
                with self.subTest(timestep=dt):
                    self.assertTrue(np.isfinite(suggestions).all())
                    self.assertEqual(suggestions[0], suggestions[1])
                    np.testing.assert_array_equal(states[0], states[1])
        finally:
            for name, _ in p._fields_:
                if name != "n_mrk":
                    ascot2py.libascot_deallocate(getattr(p, name))
            a5.simulation_free()

    def test_mhd_gyroangle(self):
        """A mode without amplitude must not change the adaptive GC step."""
        from a5py.ascot5io.mhd import MHD_STAT
        from a5py.ascot5io.options import Opt

        a5 = Ascot("unittest.h5")
        a5.data.active.efield.activate()
        opt = Opt.get_default()
        opt.update({"SIM_MODE": 2, "ENABLE_ORBIT_FOLLOWING": 1,
                    "ENABLE_ADAPTIVE": 1, "ADAPTIVE_TOL_ORBIT": 1e-10,
                    "ADAPTIVE_MAX_DRHO": 0.1, "ADAPTIVE_MAX_DPHI": 2,
                    "FIXEDSTEP_USE_USERDEFINED": 1,
                    "FIXEDSTEP_USERDEFINED": 1e-8,
                    "ENDCOND_SIMTIMELIM": 1, "ENDCOND_LIM_SIMTIME": 1e-6,
                    "ENDCOND_MAX_MILEAGE": 1e-6})
        mrk = Marker.generate("gc", n=10, species="alpha")
        mrk["r"][:] = np.linspace(6.8, 7.6, 10)
        mrk["phi"][:] = 90
        mrk["energy"][:] = 3.5e6
        mrk["pitch"][:] = 0.5
        mhd = MHD_STAT.create_dummy()
        mhd["amplitude"] = np.zeros(mhd["nmode"])
        zeta = []
        for enable_mhd in [0, 1]:
            opt["ENABLE_MHD"] = enable_mhd
            try:
                a5.simulation_initinputs(mhd=mhd)
                a5.simulation_initoptions(**opt)
                a5.simulation_initmarkers(**mrk)
                run = a5.simulation_run(printsummary=False)
                zeta.append(run.getstate("zeta", state="end").to("rad").v)
            finally:
                a5.simulation_free()
        np.testing.assert_allclose(
            np.exp(1j*zeta[1]), np.exp(1j*zeta[0]), rtol=0, atol=1e-6)

    def test_gc_collision_repeated_pitch_reflection(self):
        """Large finite kicks must retain nonnegative magnetic moment."""
        import ctypes
        from a5py.ascotpy import ascot2py

        a5 = Ascot("unittest.h5")
        original = a5.data.bfield.active
        a5.data.active.efield.activate()
        a5.data.create_input("B_TC", bxyz=np.array([0., 0., 2.]),
                            jacobian=np.zeros((3, 3)), rhoval=0.5,
                            activate=True)
        marker = Marker.generate("gc", n=1, species="alpha")
        marker["r"][:] = 7.6
        marker["phi"][:] = 0
        marker["energy"][:] = 3.5e6
        marker["pitch"][:] = 0.3
        p = ascot2py.particle_simd_gc()
        ascot2py.particle_allocate_gc(ctypes.byref(p), 1)
        data = type(a5._sim.mccc_data)()
        library = ascot2py._libraries["libascot.so"]
        initialize = library.mccc_init
        initialize.argtypes = [ctypes.POINTER(type(data)), ctypes.c_int,
                               ctypes.c_int, ctypes.c_int]
        initialize(ctypes.byref(data), 0, 1, 0)
        kernel = library.mccc_gc_euler
        kernel.argtypes = [ctypes.POINTER(ascot2py.particle_simd_gc),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ascot2py.B_field_data),
            ctypes.POINTER(type(a5._sim.plasma_data)),
            ctypes.POINTER(type(data)), ctypes.POINTER(ctypes.c_double)]
        try:
            a5.simulation_initinputs()
            a5.simulation_initmarkers(**marker)
            for noise in [-1e4, 1e4]:
                with self.subTest(noise=noise):
                    err = ascot2py.particle_state_to_gc(
                        ctypes.byref(a5._inistate[0]), 0,
                        ctypes.byref(p), 0, ctypes.byref(a5._sim.B_data))
                    self.assertEqual(err, 0)
                    h = (ctypes.c_double * 1)(0.01)
                    rnd = (ctypes.c_double * 5)(0, 0, 0, 0, noise)
                    kernel(ctypes.byref(p), h,
                        ctypes.byref(a5._sim.B_data),
                        ctypes.byref(a5._sim.plasma_data),
                        ctypes.byref(data), rnd)
                    self.assertEqual(p.err[0], 0)
                    self.assertTrue(np.isfinite([p.ppar[0], p.mu[0]]).all())
                    self.assertGreaterEqual(p.mu[0], 0)
        finally:
            for name, _ in p._fields_:
                if name != "n_mrk":
                    ascot2py.libascot_deallocate(getattr(p, name))
            a5.simulation_free()
            original.activate()

    def test_gc_collision_field_cache(self):
        """Collisions must cache the field at the stored cumulative angle."""
        import ctypes
        from a5py.ascot5io.options import Opt
        from a5py.ascotpy import ascot2py

        a5 = Ascot("unittest.h5")
        original = a5.data.bfield.active
        a5.data.active.efield.activate()
        a5.data.create_input("B_TC", bxyz=np.array([1.0, 2.0, 3.0]),
                             jacobian=np.zeros((3, 3)), rhoval=0.5,
                             activate=True)
        opt = Opt.get_default()
        opt.update(SIM_MODE=2, ENABLE_ORBIT_FOLLOWING=1,
                   ENABLE_COULOMB_COLLISIONS=1, ENABLE_ADAPTIVE=1,
                   ADAPTIVE_TOL_ORBIT=1e-10, ENDCOND_SIMTIMELIM=1,
                   ENDCOND_MAX_MILEAGE=1e-6)
        mrk = Marker.generate("gc", n=1, species="alpha")
        mrk["r"][:] = 7.6
        mrk["phi"][:] = np.rad2deg(1e5)
        mrk["energy"][:] = 3.5e6
        mrk["pitch"][:] = 0.9
        try:
            a5.simulation_initinputs()
            a5.simulation_initoptions(**opt)
            a5.simulation_initmarkers(**mrk)
            run = a5.simulation_run(printsummary=False)
            endcond = run.getstate("endcond", state="end")
            self.assertTrue(State.endcond_check(
                int(endcond[0]), "TLIM NOT ABORTED"))
            end = a5._endstate[0]
            field = (ctypes.c_double * 15)()
            err = ascot2py.B_field_eval_B_dB(
                field, end.r, end.phi, end.z, end.time,
                ctypes.byref(a5._sim.B_data))
            self.assertEqual(err, 0)
            np.testing.assert_array_equal(
                [end.B_r, end.B_phi, end.B_z],
                [field[0], field[4], field[8]])
        finally:
            a5.simulation_free()
            original.activate()

    def test_particle_mass_units(self):
        """Serialized amu masses and explicitly unitful masses give SI momentum."""
        native = Ascot("unittest.h5")
        markers = Marker.generate("prt", n=3, species="proton")
        markers["r"][:] = 7.6
        markers["phi"][:] = [10, 30, 90]
        markers["vr"][:] = [1e6, -2e6, 3e6]
        markers["vphi"][:] = [2e6, 1e6, -1e6]
        markers["vz"][:] = [-.5e6, .8e6, 1.5e6]
        velocity = np.column_stack([markers[k].to("m/s").v
                                    for k in ["vr", "vphi", "vz"]])
        mass = markers["mass"].to("kg").v
        gamma = 1/np.sqrt(1 - np.sum(velocity**2, axis=1)/299792458.0**2)
        expected = mass[:, None]*gamma[:, None]*velocity
        try:
            native.input_init(bfield=True)
            with tempfile.TemporaryDirectory() as directory:
                saved = Ascot(str(Path(directory)/"particles.h5"), create=True)
                saved.data.create_input("prt", **markers)
                loaded = saved.data.marker.active.read()
                si = dict(markers, mass=markers["mass"].to("kg"))
                for label, values in [("HDF5", loaded), ("amu", markers), ("kg", si)]:
                    with self.subTest(mass_units=label):
                        native.simulation_initmarkers(**values)
                        actual = np.array([[getattr(native._inistate[i], k)
                                            for k in ["p_r", "p_phi", "p_z"]]
                                           for i in range(3)])
                        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
                        self.assertTrue(all(native._inistate[i].err == 0 for i in range(3)))
        finally:
            native.simulation_free()

    def test_gc_conservation(self):
        """Adaptive GC tolerance must control drift over a long static orbit."""
        from a5py.ascot5io.mhd import MHD_STAT
        from a5py.ascot5io.options import Opt

        a5 = Ascot("unittest.h5")
        a5.data.active.efield.activate()
        opt = Opt.get_default()
        opt.update({"SIM_MODE": 2, "ENABLE_ORBIT_FOLLOWING": 1,
                    "ENABLE_ADAPTIVE": 1, "ADAPTIVE_TOL_ORBIT": 1e-10,
                    "ADAPTIVE_MAX_DRHO": 0.1, "ADAPTIVE_MAX_DPHI": 2,
                    "FIXEDSTEP_USE_USERDEFINED": 1,
                    "FIXEDSTEP_USERDEFINED": 1e-8,
                    "ENDCOND_SIMTIMELIM": 1, "ENDCOND_LIM_SIMTIME": 0.34,
                    "ENDCOND_MAX_MILEAGE": 0.34, "ENABLE_ORBITWRITE": 1,
                    "ORBITWRITE_MODE": 1, "ORBITWRITE_INTERVAL": 3.4e-5,
                    "ORBITWRITE_NPOINT": 10010})
        mrk = Marker.generate("gc", n=2, species="proton")
        mrk["r"][:] = 7.6
        mrk["phi"][:] = 90
        mrk["energy"][:] = 55000
        mrk["pitch"] = np.array([0.4, 0.9])
        # A mode without amplitude selects the MHD variant of the same step
        mhd = MHD_STAT.create_dummy()
        mhd["amplitude"] = np.zeros(mhd["nmode"])
        for enable_mhd in [0, 1]:
            opt["ENABLE_MHD"] = enable_mhd
            try:
                a5.simulation_initinputs(mhd=mhd)
                a5.simulation_initoptions(**opt)
                a5.simulation_initmarkers(**mrk)
                run = a5.simulation_run(printsummary=False)
                for mid in [1, 2]:
                    with self.subTest(marker=mid, mhd=enable_mhd):
                        endcond = run.getstate("endcond", state="end", ids=mid)
                        self.assertTrue(State.endcond_check(
                            int(endcond[0]), "TLIM NOT ABORTED"))
                        time, energy, momentum = run.getorbit(
                            "mileage", "ekin", "ptor", ids=mid)
                        energy0, momentum0 = run.getstate(
                            "ekin", "ptor", state="ini", ids=mid)
                        self.assertGreater(time.max().to("s").v, 0.339)
                        for value, initial in [(energy, energy0),
                                               (momentum, momentum0)]:
                            self.assertTrue(np.isfinite(value).all())
                            self.assertLess(
                                np.max(np.abs(value/initial - 1)), 1e-6)
            finally:
                a5.simulation_free()

    def test_initandsim(self):
        """Test :class:`Ascotpy` initialization and simulation routines.
        """
        a5 = Ascot("unittest.h5")
        a5.data.active.efield.activate()
        allinps = ["bfield", "efield", "plasma", "wall", "neutral", "boozer",
                    "mhd", "asigma"]

        # Test basic init and free
        a5.input_init()
        inps = a5.input_initialized()
        self.assertCountEqual(inps.keys(), allinps,
                              "Not all inputs were initialized.")
        a5.input_free()
        inps = a5.input_initialized()
        self.assertTrue(len(inps) == 0,
                        "Not all inputs were free'd.")

        # Test explicit init and free
        a5.input_init(efield=True)
        inps = a5.input_initialized()
        self.assertCountEqual(inps.keys(), ["efield"],
                              "Explicit initialization failed.")
        a5.input_free(bfield=True)
        inps = a5.input_initialized()
        self.assertCountEqual(inps.keys(), ["efield"],
                              "Explicit free failed.")
        a5.input_free(efield=True)
        inps = a5.input_initialized()
        self.assertTrue(len(inps) == 0,
                        "Explicit free failed.")

        # Test init and free with multiple inputs of same type
        a5.input_init(efield=True)
        inps = a5.input_initialized()
        self.assertEqual(inps["efield"], a5.data.efield.active.get_qid(),
                         "Initialized input was not the active one.")

        try:
            a5.input_init(efield=True)
        except AscotInitException:
            self.fail("Re-initializing same input failed.")

        with self.assertRaises(
                AscotInitException,
                msg="Initializing occupied input did not raise exception."):
            a5.input_init(efield=a5.data.efield["UNUSED"].get_qid())

        with self.assertRaises(
                AscotIOException,
                msg="Initializing nonexistent input did not raise exception."):
            a5.input_init(efield="0123456789")

        try:
            a5.input_init(efield=a5.data.efield["UNUSED"].get_qid(),
                          switch=True)
        except AscotInitException:
            self.fail("Switch did not work.")

        a5.input_free(efield=True)
        inps = a5.input_initialized()
        self.assertTrue(len(inps) == 0,
                        "Not all inputs were free'd.")

        # Double free should be ok
        a5.input_free(bfield=True)
        a5.input_free()

        # Test init from run
        a5.data.efield["UNUSED"].activate()
        a5.input_init(run=True, efield=True)
        inps = a5.input_initialized()
        self.assertEqual(inps["efield"], a5.data.active.efield.get_qid(),
                         "Initialized input was not the correct one.")
        a5.input_free(efield=True)

        # Give run QID, init all inputs
        a5.input_init(run=a5.data.active.get_qid())
        inps = a5.input_initialized()
        self.assertEqual(inps["efield"], a5.data.active.efield.get_qid(),
                         "Initialized input was not the correct one.")
        a5.input_free()
        a5.data.active.efield.activate()

        # Test packing
        a5.simulation_initinputs()
        with self.assertRaises(
                AscotInitException,
                msg="Trying to init packed data should raise an exception."):
            a5.input_init(efield=a5.data.efield["UNUSED"].get_qid())

        # Test marker and options initialization
        opt = a5.data.options.active.read()
        opt.update({"ENDCOND_MAX_MILEAGE" : 1e-10})
        a5.simulation_initoptions(**opt)

        mrk = a5.data.marker.active.read()
        a5.simulation_initmarkers(**mrk)

        # Run simulation and test output initialization
        a5.simulation_run(printsummary=False)

        # Verify that simulations can't be run when data is occupied
        with self.assertRaises(
                AscotInitException,
                msg="Trying to run with occupied output should cause an error"):
            a5.simulation_run(printsummary=False)

        # This should run
        a5.simulation_free(diagnostics=True)
        a5.simulation_run(printsummary=False)
        a5.simulation_free(diagnostics=True)

        # Can't run when input is missing
        a5.simulation_free(markers=True, diagnostics=True)
        with self.assertRaises(
                AscotInitException,
                msg="Trying to run without markers should cause an error"):
            a5.simulation_run(printsummary=False)

        # Init markers but free inputs
        a5.simulation_initmarkers(**mrk)
        a5.simulation_free(inputs=True)
        with self.assertRaises(
                AscotInitException,
                msg="Trying to run without input should cause an error"):
            a5.simulation_run(printsummary=False)

        # Free everyting
        a5.simulation_free()
        with self.assertRaises(
                AscotInitException,
                msg="Trying to run without input should cause an error"):
            a5.simulation_run(printsummary=False)

    def test_eval_many_quantities(self):
        """Unit conversion must preserve all requested field quantities."""
        a5 = Ascot("unittest.h5")
        quantities = ["br", "bphi", "bz", "brdr", "brdphi", "brdz",
                      "bphidr", "bphidphi", "bphidz", "bzdr", "bzdphi",
                      "bzdz", "rho"] * 4
        point = (6.2 * unyt.m, 0 * unyt.deg, 0 * unyt.m, 0 * unyt.s)
        a5.input_init(bfield=True)
        try:
            actual = a5.input_eval(*point, *quantities)
            self.assertEqual(len(actual), len(quantities))
            for name, value in zip(quantities, actual):
                expected = a5.input_eval(*point, name)
                self.assertEqual(value.units, expected.units)
                np.testing.assert_array_equal(value.v, expected.v)
        finally:
            a5.input_free()

    def test_eval(self):
        """Test :class:`Ascotpy` evaluation routines.
        """
        a5 = Ascot("unittest.h5")

        # Input evaluations
        a5.input_init()
        inputqnts = a5.input_eval_list(show=False)
        r = 6.2 * unyt.m; phi = 0 * unyt.deg; z = 0 * unyt.m; t = 0 * unyt.s
        br, bphi, bz = a5.input_eval(r, phi, z, t, "br", "bphi", "bz")
        for q in inputqnts:
            out = a5.input_eval(r, phi, z, t, q)
        a5.input_free()

        # State evaluations
        a5.input_init(bfield=True)
        e, v, m = a5.data.active.getstate(
            "ekin", "vpar", "mu", endcond="tlim", ids=1)
        self.assertTrue(
            e.units == unyt.eV and v.units == unyt.m/unyt.s and \
            m.units == unyt.eV/unyt.T and e.size==1 and v.size==1 and \
            m.size==1,
            "State evaluation failed")
        outputqnts = a5.data.active.getstate_list()
        for q in outputqnts:
            out = a5.data.active.getstate(q)

        # Orbit evaluations
        e, v, m = a5.data.active.getorbit(
            "ekin", "vpar", "mu", endcond="tlim", ids=1)
        self.assertTrue(
            e.units == unyt.eV and v.units == unyt.m/unyt.s and \
            m.units == unyt.eV/unyt.T,
            "Orbit evaluation failed")
        outputqnts = a5.data.active.getorbit_list()
        for q in outputqnts:
            out = a5.data.active.getorbit(q)
        a5.input_free()

        # Packing should not prevent input evaluation
        a5.simulation_initinputs()
        out = a5.input_eval(r, phi, z, t, "bnorm")

        # Prepare simulation data
        opt = a5.data.options.active.read()
        opt.update({"ENDCOND_MAX_MILEAGE" : 1e-7})
        a5.simulation_initoptions(**opt)
        mrk = a5.data.marker.active.read()
        a5.simulation_initmarkers(**mrk)
        vrun = a5.simulation_run(printsummary=False)

        # Virtual state evaluations
        e, v, m = vrun.getstate(
            "ekin", "vpar", "mu", endcond="tlim", ids=1)
        self.assertTrue(
            e.units == unyt.eV and v.units == unyt.m/unyt.s and \
            m.units == unyt.eV/unyt.T and e.size==1 and v.size==1 and \
            m.size==1,
            "Virtual state evaluation failed")
        outputqnts = a5.data.active.getstate_list()
        for q in outputqnts:
            out = vrun.getstate(q)

        # Virtual orbit evaluations
        out = vrun.getorbit("r", "phi", "z")
        e, v, m = vrun.getorbit(
            "ekin", "vpar", "mu", endcond="tlim", ids=1)
        self.assertTrue(
            e.units == unyt.eV and v.units == unyt.m/unyt.s and \
            m.units == unyt.eV/unyt.T,
            "Virtual orbit evaluation failed")
        outputqnts = vrun.getorbit_list()
        for q in outputqnts:
            out = a5.data.active.getorbit(q)
        a5.simulation_free()

    def test_dist(self):
        """Test distribution postprocessing.
        """
        a5 = Ascot("unittest.h5")

        # Test volume calculation
        R,Z = np.meshgrid(np.linspace(3,7,101), np.linspace(-2,2,101))
        psi = np.sqrt((R-5)**2 + (Z-0)**2)
        bdata = {"rmin":3, "rmax":7, "nr":101, "zmin":-2, "zmax":2, "nz":101,
                 "axisr":5, "axisz":0, "psi":psi, "psi0":0, "psi1":1,
                 "br":psi*0, "bphi":psi*0, "bz":psi*0}
        qid = a5.data.create_input("B_2DS", **bdata).split("_")[-1]

        try:
            a5.input_init(bfield=qid)
            vol1, area1, r1, p1, z1 = a5.input_rhovolume(
                method="prism", nrho=5, ntheta=4, nphi=3, return_area=True,
                return_coords=True)
            vol2, area2, r2, p2, z2 = a5.input_rhovolume(
                method="mc", nrho=5, ntheta=4, nphi=3, return_area=True,
                return_coords=True)
            a5.input_free()
        except:
            a5.input_free()
            raise

        print(r1.shape, r2.shape)
        print(p1.shape, p2.shape)
        print(z1.shape, z2.shape)
        delta = 1
        vol0 = 2*np.pi*5*np.pi*1.0**2
        print(
            """
            Volume calculation:
            %3.3f %3.3f %3.3f
            """ % (np.sum(vol1).v, np.sum(vol2).v, vol0)
        )
        self.assertAlmostEqual(
            np.sum(vol1).v, vol0, None, "Volume calculation with prism failed",
            delta)
        self.assertAlmostEqual(
            np.sum(vol2).v, vol0, None, "Volume calculation with MC failed",
            delta)
        area0 = np.pi*1.0**2
        print(
            """
            Area calculation:
            %3.3f %3.3f %3.3f
            """ % (np.sum(area1[:,:,0]).v, np.sum(area2[:,:,0]).v, area0)
        )
        self.assertAlmostEqual(
            np.sum(area1[:,:,0]).v, area0, None,
            "Area calculation with prism failed", delta)
        self.assertAlmostEqual(
            np.sum(area2[:,:,0]).v, area0, None,
            "Area calculation with MC failed", delta)

        # Test distribution initializing
        a5.input_init(bfield=True)
        a5.data.active.getdist("5d")
        a5.data.active.getdist("rho5d")
        a5.data.active.getdist("6d")
        a5.data.active.getdist("rho6d")
        a5.data.active.getdist("com")

        # Test slicing, interpolating, and integrating
        dist = a5.data.active.getdist("5d")
        dist.integrate(charge=np.s_[:], time=np.s_[:])
        self.assertFalse("charge" in dist.abscissae, "Integration failed")
        self.assertFalse("time"   in dist.abscissae, "Integration failed")

        dist.slice(ppar=np.s_[0], pperp=np.s_[0])
        self.assertTrue(dist.abscissa("ppar").size == 1, "Slicing failed")
        self.assertTrue(dist.abscissa("pperp").size == 1, "Slicing failed")

        out = dist.interpolate(phi=2*unyt.deg, r=6.2*unyt.m)
        self.assertEqual(out.size, dist.abscissa("z").size,
                         "Integration/slicing/interpolation failed")

        # Get 5D distribution in both momentum spaces and verify the number of
        # particles is same
        dist    = a5.data.active.getdist("5d")
        exidist = a5.data.active.getdist("5d", exi=True, ekin_edges=10,
                                         pitch_edges=20, plotexi=False)
        time, weight = a5.data.active.getstate("mileage", "weight", state="end")
        self.assertAlmostEqual(np.sum(dist.histogram().v),
                               np.sum(time*weight).v, None,
                               "Distribution not valid",
                               0.001)
        self.assertAlmostEqual(np.sum(exidist.histogram().v),
                               np.sum(time*weight).v, None,
                               "Converting ppar-pperp to ekin-pitch failed",
                               0.001)

        rhodist    = a5.data.active.getdist("rho5d")
        rhoexidist = a5.data.active.getdist("rho5d", exi=True)
        mom1 = a5.data.active.getdist_moments(dist, "density")
        mom2 = a5.data.active.getdist_moments(exidist, "density")
        mom3 = a5.data.active.getdist_moments(rhodist, "density")
        mom4 = a5.data.active.getdist_moments(rhoexidist, "density")
        a5.input_free()
        print(np.sum(mom1.ordinate("density") * mom1.volume),
              np.sum(mom2.ordinate("density") * mom2.volume),
              np.sum(mom3.ordinate("density") * mom3.volume),
              np.sum(mom4.ordinate("density") * mom4.volume))

        self.assertAlmostEqual(np.sum(mom1.ordinate("density") * mom1.volume).v,
                               np.sum(time*weight).v, None,
                               "Converting ppar-pperp to ekin-pitch failed",
                               0.001)
        self.assertAlmostEqual(np.sum(mom2.ordinate("density") * mom2.volume).v,
                               np.sum(time*weight).v, None,
                               "Converting ppar-pperp to ekin-pitch failed",
                               0.001)
        self.assertAlmostEqual(np.sum(mom3.ordinate("density") * mom3.volume).v,
                               np.sum(time*weight).v, None,
                               "Converting ppar-pperp to ekin-pitch failed",
                               0.001)
        self.assertAlmostEqual(np.sum(mom4.ordinate("density") * mom4.volume).v,
                               np.sum(time*weight).v, None,
                               "Converting ppar-pperp to ekin-pitch failed",
                               0.001)

class TestEnergyPitchDistribution(unittest.TestCase):
    def test_default_energy_range_covers_momentum_grid(self):
        from a5py.ascot5io.dist import Dist, DistData
        from a5py.physlib import energy_momentum

        mass = 2 * unyt.amu
        momentum = 1e6 * unyt.amu * unyt.m / unyt.s
        histogram = np.array([[1, 3], [2, 4]]) * unyt.particles
        dist = DistData(histogram, ppar=np.array([-8, 0, 4]) * momentum,
                        pperp=np.array([0, 6, 12]) * momentum)

        converted = Dist.ppappe2ekinpitch(dist, mass)
        self.assertAlmostEqual(converted.histogram().sum().to_value("particles"),
                               histogram.sum().to_value("particles"))
        corner_energy = energy_momentum(mass, np.hypot(8, 12) * momentum)
        self.assertAlmostEqual(converted.abscissa_edges("ekin")[-1].to_value("keV"),
                               corner_energy.to_value("keV"))

class TestPowerDeposition(unittest.TestCase):
    """Energy transfer for the exactly solvable Cartesian thermal bath."""

    def test_diffusive_energy_transfer(self):
        from a5py.ascot5io.dist import Dist, DistData, DistMoment
        from a5py import physlib

        mass = unyt.mp
        temperature = 1000 * unyt.eV
        gamma = np.array([1.0, 2.0, 3.0]) / unyt.s

        class ThermalBath:
            def input_eval_collcoefs(self, ma, qa, r, phi, z, t, v,
                                     *coefs, grid=False):
                diffusion = (gamma * temperature / ma).to("m**2/s**3")
                d = np.broadcast_to(diffusion.v[:, None, None],
                                    (3, r.size, v.size)).copy()*diffusion.units
                k = -gamma[:, None, None]*v + 2*d/v
                values = {"k": k, "dpara": d}
                out = [values[c] for c in coefs]
                return out[0] if len(out) == 1 else out

        edges = dict(r=np.array([5.0, 6.0])*unyt.m,
                     phi=np.array([0.0, 1.0])*unyt.rad,
                     z=np.array([0.0, 1.0])*unyt.m,
                     ppar=np.array([-2.0, 0.0, 2.0])*1e-21*unyt.kg*unyt.m/unyt.s,
                     pperp=np.array([0.0, 1.0, 2.0, 3.0])*1e-21*unyt.kg*unyt.m/unyt.s,
                     time=np.array([0.0, 1.0])*unyt.s,
                     charge=np.array([0.5, 1.5])*unyt.e)
        for equilibrium in [False, True]:
            with self.subTest(equilibrium=equilibrium):
                if equilibrium:
                    speed = np.sqrt(3*temperature/mass).to("m/s")
                    momentum = mass*speed/np.sqrt(1-(speed/unyt.c)**2)
                    edges["ppar"] = np.array([-0.1, 0.1])*momentum
                    edges["pperp"] = np.array([0.9, 1.1])*momentum
                shape = tuple(len(e)-1 for e in edges.values())
                histogram = np.arange(1, np.prod(shape)+1).reshape(shape)*unyt.dimensionless
                dist = DistData(histogram, **edges)
                original = dist.histogram().copy()
                xyz = np.ones((1, 1, 1))
                moment = DistMoment(
                    edges["r"], edges["phi"], edges["z"], 5.5*xyz*unyt.m,
                    0.5*xyz*unyt.rad, 0.5*xyz*unyt.m,
                    xyz*unyt.m**2, xyz*unyt.m**3, False)
                ppa, ppe = np.meshgrid(dist.abscissa("ppar"),
                                       dist.abscissa("pperp"), indexing="ij")
                v = physlib.velocity_momentum(mass, np.sqrt(ppa**2+ppe**2))
                occupation = histogram[0, 0, 0, :, :, 0, 0]
                # The Cartesian bath has d<E>/dt = -2 gamma E + 3 gamma T.
                expected = np.array([
                    np.sum(occupation*g*(mass*v**2-3*temperature)).to("W").v
                    for g in gamma])*unyt.W / (1*unyt.m**3)
                for method, reference in [
                        ("powerdep", np.sum(expected)),
                        ("electronpowerdep", expected[0]),
                        ("ionpowerdep", np.sum(expected[1:]))]:
                    with self.subTest(method=method):
                        getattr(Dist, method)(ThermalBath(), mass, dist, moment)
                        actual = moment.ordinate(method).to("W/m**3")
                        scale = np.sum(histogram)*np.sum(gamma)*temperature
                        self.assertLess(np.max(np.abs(actual-reference)).v,
                                        1e-10*scale.to("W").v)
                np.testing.assert_array_equal(dist.histogram(), original)
                np.testing.assert_allclose(
                    moment.ordinate("powerdep"),
                    moment.ordinate("electronpowerdep")
                    + moment.ordinate("ionpowerdep"), rtol=1e-12, atol=1e-30)

class TestCollisionCoefficients(unittest.TestCase):
    """Collision derivatives must include the speed-dependent logarithm."""

    def test_native_speed_derivatives(self):
        with tempfile.TemporaryDirectory() as directory:
            a5 = Ascot(str(Path(directory) / "input.h5"), create=True)
            a5.data.create_input("B_TC", bxyz=np.array([0., 0., 2.]),
                jacobian=np.zeros((3, 3)), rhoval=0.5, activate=True)
            a5.data.create_input("plasma_1D", nrho=3, nion=2,
                anum=np.array([1, 12]), znum=np.array([1, 6]),
                mass=np.array([1., 12.]), charge=np.array([1, 6]),
                rho=np.array([0., 0.5, 2.]), edensity=np.full(3, 9.2e19),
                idensity=np.tile([8e19, 2e18], (3, 1)),
                etemperature=np.full(3, 1000.),
                itemperature=np.full(3, 1000.), vtor=np.zeros(3), activate=True)
            a5.input_init(bfield=True, plasma=True)
            try:
                for mass, charge in [(1.6726e-27, 1), (6.6904e-27, 2)]:
                    for speed in [2e4, 1e5, 5e5, 2e6, 1e7]:
                        with self.subTest(mass=mass, speed=speed):
                            h = speed*1e-5
                            v = np.array([speed-h, speed, speed+h])*unyt.m/unyt.s
                            d, dd, q, dq, k, f, dp = a5.input_eval_collcoefs(
                                mass*unyt.kg, charge*1.602176634e-19*unyt.C,
                                6.5*unyt.m, 0*unyt.rad, 0*unyt.m, 0*unyt.s,
                                v, "dpara", "ddpara", "q", "dq", "k", "f", "dperp")
                            np.testing.assert_allclose(dd[:, 0, 1].v,
                                (d[:, 0, 2]-d[:, 0, 0]).v/(2*h), rtol=3e-5)
                            np.testing.assert_allclose(dq[:, 0, 1].v,
                                (q[:, 0, 2]-q[:, 0, 0]).v/(2*h), rtol=3e-5)
                            np.testing.assert_allclose(k[:, 0, 1].v,
                                f[:, 0, 1].v+2*dp[:, 0, 1].v/speed, rtol=1e-10)
            finally:
                a5.input_free()

    def test_paired_positions_and_speeds(self):
        with tempfile.TemporaryDirectory() as directory:
            a5 = Ascot(str(Path(directory) / "input.h5"), create=True)
            psi = np.tile(np.linspace(0., 1., 5)[:, None], (1, 5))
            a5.data.create_input("B_2DS", nr=5, nz=5, rmin=4., rmax=8.,
                zmin=-2., zmax=2., axisr=4., axisz=0., psi0=0., psi1=1.,
                psi=psi, br=np.zeros_like(psi), bphi=np.full_like(psi, 2.),
                bz=np.zeros_like(psi), activate=True)
            density = np.array([1e19, 2e19, 4e19])
            a5.data.create_input("plasma_1D", nrho=3, nion=1,
                anum=np.array([1]), znum=np.array([1]), mass=np.array([1.]),
                charge=np.array([1]), rho=np.array([0., 0.5, 1.]),
                edensity=density, idensity=density[:, None],
                etemperature=np.full(3, 1000.), itemperature=np.full(3, 1000.),
                vtor=np.zeros(3), activate=True)
            a5.input_init(bfield=True, plasma=True)
            try:
                zeros = np.zeros(2)
                coordinates = (np.array([5., 7.]) * unyt.m, zeros * unyt.rad,
                               zeros * unyt.m, zeros * unyt.s)
                speeds = np.array([1e5, 2e6]) * unyt.m / unyt.s
                args = (1 * unyt.mp, 1 * unyt.e, *coordinates)
                grid = a5.input_eval_collcoefs(*args, speeds, "nu")
                self.assertEqual(grid.shape, (2, 2, 2))
                self.assertFalse(np.allclose(grid[:, 0, 0].v, grid[:, 1, 0].v))
                self.assertFalse(np.allclose(grid[:, 1, 0].v, grid[:, 1, 1].v))
                paired = a5.input_eval_collcoefs(*args, speeds, "nu", grid=False)
                np.testing.assert_allclose(
                    paired.v, np.diagonal(grid.v, axis1=1, axis2=2))

                shared = a5.input_eval_collcoefs(*args, speeds[0], "nu")
                self.assertEqual(shared.shape, (2, 2, 1))
                np.testing.assert_allclose(shared.v[:, :, 0], grid.v[:, :, 0])
                shared = a5.input_eval_collcoefs(*args, speeds[0], "nu", grid=False)
                np.testing.assert_allclose(shared.v, grid.v[:, :, 0])
                empty = a5.input_eval_collcoefs(*args, speeds[:0], "nu")
                self.assertEqual(empty.shape, (2, 2, 0))
                with self.assertRaisesRegex(ValueError, "one speed per position"):
                    a5.input_eval_collcoefs(*args, speeds[[0, 1, 0]],
                                           "nu", grid=False)
            finally:
                a5.input_free()


class TestAdaptiveTimeLimit(unittest.TestCase):
    """Adaptive GC steps must end at the requested physical time."""

    def test_final_collision_step_respects_time_limits(self):
        binary = Path(__file__).resolve().parents[2] / "build/ascot5_main"
        for reverse, mileage_limit in [(False, False), (False, True),
                                        (True, False)]:
            with self.subTest(reverse=reverse, mileage=mileage_limit):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "input.h5"
                    a5 = Ascot(str(path), create=True)
                    a5.data.create_input("B_TC", bxyz=np.array([0., 0., 2.]),
                        jacobian=np.zeros((3, 3)), rhoval=0.5, activate=True)
                    a5.data.create_input("E_TC", exyz=np.zeros(3), activate=True)
                    a5.data.create_input("plasma_1D", nrho=3, nion=1,
                        anum=np.array([1]), znum=np.array([1]),
                        mass=np.array([1.007276466621]), charge=np.array([1]),
                        rho=np.array([0., 0.5, 2.]), edensity=np.full(3, 1e20),
                        idensity=np.full((3, 1), 1e20),
                        etemperature=np.full(3, 1000.),
                        itemperature=np.full(3, 1000.), vtor=np.zeros(3),
                        activate=True)
                    for kind in ["wall_2D", "N0_1D", "Boozer", "MHD_STAT",
                                 "asigma_loc"]:
                        a5.data.create_input(kind, activate=True)
                    marker = Marker.generate("gc", n=8, species="H1")
                    marker["r"][:] = 6.5
                    marker["phi"][:] = 0
                    marker["z"][:] = 0
                    marker["energy"][:] = 55000
                    marker["pitch"][:] = 0.7
                    marker["time"][:] = 0.1 if reverse else 0
                    a5.data.create_input("gc", **marker, activate=True)
                    from a5py.ascot5io.options import Opt
                    options = Opt.get_default()
                    options.update(SIM_MODE=2, ENABLE_ADAPTIVE=1,
                        ENABLE_ORBIT_FOLLOWING=int(reverse),
                        ENABLE_COULOMB_COLLISIONS=int(not reverse),
                        DISABLE_ENERGY_CCOLL=1, DISABLE_GCDIFF_CCOLL=1,
                        FIXEDSTEP_USE_USERDEFINED=1,
                        FIXEDSTEP_USERDEFINED=0.006, REVERSE_TIME=int(reverse),
                        ENDCOND_SIMTIMELIM=1, ENDCOND_ENERGYLIM=0,
                        ENDCOND_WALLHIT=0, ENDCOND_RHOLIM=0,
                        ENDCOND_MAX_MILEAGE=0.01 if mileage_limit else 1.,
                        ENDCOND_LIM_SIMTIME=0.09 if reverse else
                            (1. if mileage_limit else 0.01))
                    a5.data.create_input("opt", **options, activate=True)
                    result = subprocess.run([str(binary), "--in=" + str(path)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True)
                    self.assertEqual(result.returncode, 0, result.stdout)
                    run = Ascot(str(path)).data.active
                    expected_time = 0.09 if reverse else 0.01
                    np.testing.assert_allclose(
                        run.getstate("time", state="end").to("s").v,
                        expected_time, rtol=0, atol=1e-15)
                    np.testing.assert_allclose(
                        run.getstate("mileage", state="end").to("s").v,
                        0.01, rtol=0, atol=1e-15)
                    np.testing.assert_array_equal(
                        run.getstate("endcond", state="end"), np.full(8, 4))

class TestFixedTimeLimit(unittest.TestCase):
    """Fixed full-orbit steps must end at the requested physical time."""

    def test_final_step_respects_time_limits(self):
        binary = Path(__file__).resolve().parents[2] / "build/ascot5_main"
        step, span = 1e-9, 1.05e-8
        for reverse, mileage_limit in [(False, False), (False, True),
                                        (True, False)]:
            with self.subTest(reverse=reverse, mileage=mileage_limit):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "input.h5"
                    a5 = Ascot(str(path), create=True)
                    a5.data.create_input("B_TC", bxyz=np.array([0., 0., 2.]),
                        jacobian=np.zeros((3, 3)), rhoval=0.5, activate=True)
                    a5.data.create_input("E_TC", exyz=np.zeros(3), activate=True)
                    for kind in ["plasma_1D", "wall_2D", "N0_1D", "Boozer",
                                 "MHD_STAT", "asigma_loc"]:
                        a5.data.create_input(kind, activate=True)
                    start = 1e-7 if reverse else 0
                    marker = Marker.generate("prt", n=8, species="H1")
                    marker["r"][:] = 6.5
                    marker["phi"][:] = 0
                    marker["z"][:] = 0
                    marker["vr"][:] = 1e6
                    marker["vphi"][:] = 2e6
                    marker["vz"][:] = 1e6
                    marker["time"][:] = start
                    a5.data.create_input("prt", **marker, activate=True)
                    from a5py.ascot5io.options import Opt
                    options = Opt.get_default()
                    options.update(SIM_MODE=1, ENABLE_ADAPTIVE=0,
                        ENABLE_ORBIT_FOLLOWING=1, ENABLE_COULOMB_COLLISIONS=0,
                        FIXEDSTEP_USE_USERDEFINED=1,
                        FIXEDSTEP_USERDEFINED=step, REVERSE_TIME=int(reverse),
                        ENDCOND_SIMTIMELIM=1, ENDCOND_ENERGYLIM=0,
                        ENDCOND_WALLHIT=0, ENDCOND_RHOLIM=0,
                        ENDCOND_MAX_MILEAGE=span if mileage_limit else 1.,
                        ENDCOND_LIM_SIMTIME=start - span if reverse else
                            (1. if mileage_limit else span))
                    a5.data.create_input("opt", **options, activate=True)
                    result = subprocess.run([str(binary), "--in=" + str(path)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True)
                    self.assertEqual(result.returncode, 0, result.stdout)
                    run = Ascot(str(path)).data.active
                    expected_time = start - span if reverse else span
                    np.testing.assert_allclose(
                        run.getstate("time", state="end").to("s").v,
                        expected_time, rtol=1e-12, atol=0)
                    np.testing.assert_allclose(
                        run.getstate("mileage", state="end").to("s").v,
                        span, rtol=1e-12, atol=0)
                    np.testing.assert_array_equal(
                        run.getstate("endcond", state="end"), np.full(8, 4))

class TestWallLoads(unittest.TestCase):
    """Wall reduction with independently known Cartesian directions."""

    def test_incidence_keeps_marker_angle_when_sorting_tiles(self):
        from a5py.routines.runmixin import RunMixin

        class Wall:
            def area(self, normal=False):
                return (np.ones(2)*unyt.m**2,
                        np.array([[1., 0.], [0., 1.], [0., 0.]]))

        class Run(RunMixin):
            wall = Wall()
            _endstate = True

            def getstate(self, *args, **kwargs):
                # Tile order deliberately opposes marker order. Each momentum
                # points normally into its own tile in Cartesian coordinates.
                return (np.array([2, 1]), np.array([2., 3.])*unyt.J,
                        np.array([5., 7.])/unyt.s,
                        np.ones(2)*unyt.kg*unyt.m/unyt.s,
                        np.zeros(2)*unyt.kg*unyt.m/unyt.s,
                        np.zeros(2)*unyt.kg*unyt.m/unyt.s,
                        np.ones(2)*unyt.kg*unyt.m/unyt.s,
                        np.array([np.pi/2, 0.])*unyt.rad)

        for weighted in [True, False]:
            ids, area, energy, particles, angle = Run().getwall_loads(
                weights=weighted)
            np.testing.assert_array_equal(ids, [1, 2])
            np.testing.assert_allclose(angle, [0., 0.], atol=1e-12)
            np.testing.assert_allclose(energy, [21., 10.] if weighted else [3., 2.])
            np.testing.assert_allclose(particles, [7., 5.] if weighted else [1., 1.])


class TestMoments(unittest.TestCase):
    """Class for testing distribution moments.
    """

    @classmethod
    def setUpClass(cls):
        """Create and run a test case.

        Assumes ascot5_main is located in the same folder.
        """
        super(TestMoments, cls).setUpClass()
        a5 = Ascot("unittest.h5", create=True)
        a5.data.create_input("options tutorial")
        a5.data.create_input("bfield analytical iter circular")
        a5.data.create_input("wall rectangular")
        a5.data.create_input("plasma flat")

        from a5py.ascot5io.marker import Marker
        mrk = Marker.generate("gc", n=1, species="alpha")
        mrk["energy"][:] = 3.5e6
        mrk["pitch"][:]  = 0.7
        mrk["r"][:]      = 7.8
        a5.data.create_input("gc", **mrk)
        a5.data.create_input("E_TC", exyz=np.array([0,0,0]))

        a5.data.create_input("N0_3D")
        a5.data.create_input("Boozer")
        a5.data.create_input("MHD_STAT")
        a5.data.create_input("asigma_loc")

        name = a5.data.options.active.new(
            ENDCOND_MAX_MILEAGE=1.5e-3, DIST_NBIN_TIME=1, DIST_MIN_CHARGE=1.5,
            DIST_MAX_CHARGE=2.5, DIST_NBIN_CHARGE=1, DIST_MIN_R=4, DIST_MAX_R=8,
            DIST_MIN_Z=-2, DIST_MAX_Z=2,
            ENABLE_DIST_6D=0, ENABLE_DIST_RHO6D=1, ENABLE_DIST_COM=0,
            DIST_NBIN_PHI=1, DIST_NBIN_R=50, DIST_NBIN_Z=100,
            DIST_NBIN_PPE=50, DIST_NBIN_PPA=50,
            DIST_NBIN_THETA=2,  DIST_NBIN_RHO=10, ENABLE_COULOMB_COLLISIONS=1,
            ORBITWRITE_NPOINT=60000)
        a5.data.options[name].activate()

        subprocess.run(["./../../build/ascot5_main", "--in=unittest.h5"],
                       stdout=subprocess.DEVNULL)

    @classmethod
    def tearDownClass(cls):
        super(TestMoments, cls).tearDownClass()
        subprocess.run(["rm", "-f", "unittest.h5"])

    def test_moments(self):
        a5 = Ascot("unittest.h5")
        ordinates = ["density", "chargedensity", "energydensity", "pressure",
                     "toroidalcurrent", "parallelcurrent", "powerdep",
                     "electronpowerdep", "ionpowerdep", "jxbtorque"]
        ordinates_exi = ["colltorque"]

        a5.input_init(bfield=True, plasma=True)
        dist    = a5.data.active.getdist("5d")
        mom     = a5.data.active.getdist_moments(dist, *ordinates)
        rhodist = a5.data.active.getdist("rho5d")
        rhomom  = a5.data.active.getdist_moments(rhodist, *ordinates)
        exidist = a5.data.active.getdist("5d", exi=True, ekin_edges=50, pitch_edges=50)
        eximom  = a5.data.active.getdist_moments(exidist, *ordinates_exi)
        rhoexidist = a5.data.active.getdist("rho5d", exi=True, ekin_edges=50, pitch_edges=50)
        rhoeximom  = a5.data.active.getdist_moments(rhoexidist, *ordinates_exi)

        re = dist.abscissa_edges("r")
        ze = dist.abscissa_edges("z")
        v1, v2 = np.meshgrid(re[1:]**2 - re[:-1]**2, ze[1:] - ze[:-1])
        vol = np.pi * v1 * v2

        rho, r, z, phi, psi, weight, time,  \
        charge, energy, vphi, vnorm, vpar,  \
        mass, p, pitch, bnorm, bphi, ppar, vperp = \
            a5.data.active.getorbit("rho", "r", "z", "phi", "psi", "weight",
                                    "mileage", "charge", "ekin", "vphi",
                                    "vnorm", "vpar", "mass", "pnorm", "pitch",
                                    "bnorm", "bphi", "ppar", "vperp")
        jphi = a5.input_eval(r, phi, z, 0, "jphi")
        ei, psii = a5.data.active.getstate("ekin", "psi", state="ini")
        ef, tf, psie = a5.data.active.getstate("ekin", "mileage", "psi", state="end")
        dt = np.diff(time, prepend=0)

        # In the online test, dt seems to have units of s already, whereas, when
        # running locally, dt has no units
        oldunit = dt.units
        dt = dt/oldunit*unyt.s

        k, nu = a5.input_eval_collcoefs(
            mass[0], charge[0], r, phi, z, time, vnorm, "k", "nu",
            grid=False)
        dEtot_d = p * dt * np.sum(k, axis=0)
        dEele_d = p * dt * k[0,:]
        dEion_d = p * dt * np.sum(k[1:,:], axis=0)
        dpsi    = np.zeros(psi.shape) * psi.units
        dpsi[0] = psi[0] - psii[0]
        dpsi[1:] = psi[1:] - psi[:-1]
        nu      = np.sum(nu, axis=0)
        k       = np.sum(k, axis=0)
        dppar   = mass * k * pitch - p * pitch * nu
        Pphi    = ppar * r * (bphi/bnorm) + charge * psi
        dPphi   = np.diff(Pphi, prepend=Pphi[0])
        try:
            dPphi.units
        except:
            dPphi *= Pphi.units

        a5.input_free()

        # Despite of the misleading names, these correspond to the integrated
        # quantities, e.g. energydensity is energy density integrated over space
        # and time, in other words, the total kinetic energy
        mrkdist = {}
        mrkdist["density"]          = weight * dt
        mrkdist["chargedensity"]    = weight * charge * dt
        mrkdist["energydensity"]    = weight * (energy * dt).to("J*s")
        vparmean = np.mean(vpar)
        parpres = weight *(mass*(vpar-vparmean)**2*dt).to("J*s")
        perppres = weight *(mass*vperp**2*dt).to("J*s")
        mrkdist["pressure"] = (parpres + 2*perppres)/3
        mrkdist["toroidalcurrent"]  = weight * ( charge * vphi * dt ).to("A*s*m")
        mrkdist["parallelcurrent"]  = weight * ( charge * vpar * dt ).to("A*s*m")
        mrkdist["powerdep"]         = weight * dEtot_d.to("J")
        mrkdist["electronpowerdep"] = weight * dEele_d.to("J")
        mrkdist["ionpowerdep"]      = weight * dEion_d.to("J")

        # The bfield expression that was used in deriving this formula assumes
        # that the plasma current is in the positive phi direction when
        # nabla(psi) increases towards separatrix. In the case that jphi would
        # have negative sign, we would need to flip this torque
        mrkdist["jxbtorque"]        = weight * (-charge * dpsi).to("N*m*s") * np.sign(jphi)

        # Multiplyin by bphi/bnorm projects onto phi direction
        mrkdist["colltorque"]       = weight * (-r*dppar*(bphi/bnorm)*dt).to("N*m*s")

        mrkdist["canmomtorque"]     = weight * (-dPphi).to("N*m*s")

        print(weight[0]*tf)
        print(f"sum(E_end - E_ini) = {((ef-ei)*weight[0]).to('W'):}")
        print("="*100)
        print(f"rzphimom.volume = {np.sum(mom.volume):f}")
        print(f"rhomom.volume = {np.sum(rhomom.volume):f}")
        print("Ordinate\nintegrated")
        print(f"{'over space':<18s}|{'rhomom':<34s}|{'mom':<34s}|{'mrkdist':<34s}")
        print("_"*120)
        for o in ordinates:
            a1 = np.sum(rhomom.ordinate(o) * rhomom.volume)
            a2 = np.sum(mom.ordinate(o) * mom.volume)
            a3 = np.sum(mrkdist[o])

            print(f"{o:18s}|{a1.v:<21.15e} {str(a1.units):12s} {a2.v:<21.15e} {str(a2.units):12s} {a3.v:<21.15e} {str(a3.units):12s}")


        # Plot jxB evaluated from marker ini and endstate
        # Yields the same result as from the marker orbit
        '''
        jxb_end_ini = weight[0] * (-charge[0] * (psie[0]-psii[0])).to("N*m*s") * np.sign(jphi)[0]
        print(f"{"jxbtorque":18s}|{"(from ini":21.15s} {"":12s} {"and end states)":21.15s} {"":12s} {jxb_end_ini.v:<21.15e} {str(jxb_end_ini.units):12s}")
        '''

        # Collisional torque needs to be evaluated from an exi distribution
        o = "colltorque"
        a1 = np.sum(rhoeximom.ordinate(o) * rhoeximom.volume)
        a2 = np.sum(eximom.ordinate(o) * eximom.volume)
        a3 = np.sum(mrkdist[o])
        print(f"{o:18s}|{a1.v:<21.15e} {str(a1.units):12s} {a2.v:<21.15e} {str(a2.units):12s} {a3.v:<21.15e} {str(a3.units):12s}")

        # Print total rate of change in angular momentum
        a5.input_init(bfield=True)
        ppar_ini, R_ini, bphi_ini, bnorm_ini= a5.data.active.getstate("ppar", "r", "bphi", "bnorm", state="ini")
        ppar_end, R_end, bphi_end, bnorm_end = a5.data.active.getstate("ppar",
         "r", "bphi", "bnorm", state="end")
        rate_of_cahnge_of_particle_angular_momentum = ((ppar_end*bphi_end/bnorm_end*R_end - ppar_ini*bphi_ini/bnorm_ini*R_ini)*weight).to("N*m")
        torque_to_bulk = -rate_of_cahnge_of_particle_angular_momentum
        a1 = np.sum(rhoeximom.ordinate("colltorque")*rhoeximom.volume
                    +rhomom.ordinate("jxbtorque") * rhomom.volume)
        a2 = np.sum(eximom.ordinate("colltorque")*eximom.volume
                    +mom.ordinate("jxbtorque") * mom.volume)
        a3 = torque_to_bulk[0]
        print(f"{'Total torque':18s}|{a1.v:<21.15e} {str(a1.units):12s} {a2.v:<21.15e} {str(a2.units):12s} {a3.v:<21.15e} {str(a3.units):12s}")

        a5.input_free(bfield=True)

class TestWallEventEnergy(unittest.TestCase):
    """Wall momentum and field caches describe the localized impact."""

    def test_localized_fo_and_gc_energy(self):
        import ctypes as ct
        from a5py.ascotpy import ascot2py as a5

        def marker(kind):
            p = getattr(a5, "particle_simd_" + kind)()
            buffers = []
            for name, typ, *_ in p._fields_:
                if isinstance(typ, type) and issubclass(typ, ct._Pointer):
                    buf = (typ._type_ * 1)()
                    setattr(p, name, buf)
                    buffers.append(buf)
            p.n_mrk = 1
            p.running[0] = 1
            p.mass[0] = 1.67262192369e-27
            p.charge[0] = 1.602176634e-19
            p.weight[0] = 7.
            return p, buffers

        sim = a5.sim_data()
        sim.endcond_active = a5.endcond_wall
        sim.B_data.type = a5.B_field_type_TC
        self.assertEqual(a5.B_TC_init(ct.byref(sim.B_data.BTC), 1., 0., 0., .7,
            (ct.c_double * 3)(1., 0., 0.), (ct.c_double * 9)()), 0)
        sim.wall_data.type = a5.wall_type_3D
        coords = [np.array(v) for v in [(1., 1., 1.), (-2., 2., 0.),
                                        (-2., -2., 2.)]]
        flags = np.zeros(1, dtype=np.int32)
        ptr = ct.POINTER(ct.c_double)
        self.assertEqual(a5.wall_3d_init(ct.byref(sim.wall_data.w3d), 1,
            *(v.ctypes.data_as(ptr) for v in coords),
            flags.ctypes.data_as(ct.POINTER(ct.c_int))), 0)
        try:
            for kind in ["fo", "gc"]:
                for turns in [0, 7]:
                    start, keep0 = marker(kind)
                    end, keep1 = marker(kind)
                    for p, t in [(start, 0.), (end, 1.)]:
                        phi = np.arctan2(.5, .5 + t) + 2*np.pi*turns
                        p.r[0] = np.hypot(.5 + t, .5)
                        p.phi[0] = phi
                        p.time[0] = 1 + 2*t
                        p.mileage[0] = 10 + 2*t
                        p.theta[0] = 2*t
                        p.B_r[0] = np.cos(phi)
                        p.B_phi[0] = -np.sin(phi)
                        if kind == "fo":
                            p.p_z[0] = 1e-22
                            p.p_r[0] = (1+t)*1e-21*np.cos(phi)
                            p.p_phi[0] = -(1+t)*1e-21*np.sin(phi)
                        else:
                            p.ppar[0] = (1+t)*1e-21
                            p.mu[0] = (1+2*t)*1e-17
                            p.zeta[0] = t
                    getattr(a5, "endcond_check_" + kind)(
                        ct.byref(end), ct.byref(start), ct.byref(sim))
                    np.testing.assert_allclose([end.B_r[0], end.B_phi[0]],
                        [np.cos(end.phi[0]), -np.sin(end.phi[0])], atol=1e-14)
                    if kind == "fo":
                        momentum = [end.p_r[0]*np.cos(end.phi[0])
                                    - end.p_phi[0]*np.sin(end.phi[0]),
                                    end.p_r[0]*np.sin(end.phi[0])
                                    + end.p_phi[0]*np.cos(end.phi[0])]
                        np.testing.assert_allclose(momentum, [1.5e-21, 0.],
                                                   atol=1e-34, rtol=1e-13)
                    else:
                        self.assertAlmostEqual(end.ppar[0]/1e-21, 1.5, places=13)
                        self.assertAlmostEqual(end.mu[0]/1e-17, 2., places=13)
                    exported = a5.particle_state()
                    getattr(a5, "particle_" + kind + "_to_state")(
                        ct.byref(end), 0, ct.byref(exported), ct.byref(sim.B_data))
                    self.assertAlmostEqual(exported.ppar/1e-21, 1.5, places=13)
                    if kind == "gc":
                        self.assertAlmostEqual(exported.mu/1e-17, 2., places=13)
        finally:
            a5.wall_3d_free(ct.byref(sim.wall_data.w3d))


class TestPlotting(unittest.TestCase):

    def tearDown(self):
        try:
            a5 = Ascot("unittest.h5")
            a5.simulation_free()
        except:
            pass
        subprocess.run(["rm", "-f", "unittest.h5"])

    def initandrunsim(self, simtime):
        a5 = Ascot("unittest.h5", create=True)
        a5.data.create_input("options tutorial")
        a5.data.create_input("bfield analytical iter circular")
        a5.data.create_input("wall rectangular")
        a5.data.create_input("plasma flat")
        a5.data.create_input("E_TC", exyz=np.array([0,0,0]))
        a5.data.create_input("N0_3D")
        a5.data.create_input("Boozer")
        a5.data.create_input("MHD_STAT")
        a5.data.create_input("asigma_loc")

        a5.simulation_initinputs()

        mrk = Marker.generate("gc", n=100, species="alpha")
        mrk["weight"][:] = 10**(10 +10*np.random.rand(100,))
        mrk["energy"][:] = 3.5e6
        mrk["pitch"][:]  = 0.99 - 1.98 * np.random.rand(100,)
        mrk["r"][:]      = np.linspace(6.2, 8.5, 100)
        a5.simulation_initmarkers(**mrk)

        opt = a5.data.options.active.read()
        opt.update(ENDCOND_MAX_MILEAGE=simtime)
        a5.simulation_initoptions(**opt)
        return a5.simulation_run(printsummary=False)

    def test_input_plotrz(self):
        a5 = Ascot("unittest.h5", create=True)
        a5.data.create_input("bfield analytical iter circular", splines=True,
                             axisymmetric=True)
        a5.data.create_input("plasma flat")
        a5.input_init(bfield=True, plasma=True)

        fig = plt.figure(figsize=(30,40))

        r = np.linspace( 3.0, 9.0,  50) * unyt.m
        z = np.linspace(-2.0, 2.0, 100) * unyt.m

        ax = fig.add_subplot(2,4,1)
        a5.input_plotrz(r, z, "bnorm", clim=[None, None], cmap=None, axes=ax)

        ax = fig.add_subplot(2,4,5)
        a5.input_plotrz(r, z, "bnorm", clim=[0, 10], cmap="Greys", axes=ax)

        ax = fig.add_subplot(2,4,2)
        a5.input_plotrz(r, z, "br", clim=[None, None], cmap=None, axes=ax)

        ax = fig.add_subplot(2,4,6)
        a5.input_plotrz(r, z, "br", clim=[-1, 1], cmap="PuOr", axes=ax)

        ax = fig.add_subplot(2,4,3)
        a5.input_plotrz(r, z, "log ne", clim=[None, None], cmap=None, axes=ax)

        ax = fig.add_subplot(2,4,7)
        a5.input_plotrz(r, z, "log ne", clim=[1e10, 1e22],
                        cmap="Greys", axes=ax)

        ax = fig.add_subplot(2,4,4)
        a5.input_plotrz(r, z, "log divb", clim=[None, None],
                        cmap=None, axes=ax)

        ax = fig.add_subplot(2,4,8)
        a5.input_plotrz(r, z, "log divb",clim=[-1e-14, 1e-14],
                        cmap="PuOr",axes=ax)

        a5.input_free()
        plt.show(block=False)

    def test_plotstate_scatter(self):
        vr = self.initandrunsim(1e-3)
        fig = plt.figure(figsize=(30,40))

        ax = fig.add_subplot(2,3,1)
        vr.plotstate_scatter("end rho", "log end ekin",
                             axesequal=False, axes=ax)

        ax = fig.add_subplot(2,3,2)
        vr.plotstate_scatter("ini rho", "log diff ekin",
                             axesequal=False, axes=ax)

        ax = fig.add_subplot(2,3,3)
        vr.plotstate_scatter("log end x", "log end y", c="log diff phi",
                             axesequal=True, axes=ax)

        ax = fig.add_subplot(2,3,4, projection="3d")
        vr.plotstate_scatter("end x", "end y", "end z",
                             axesequal=True, axes=ax)

        ax = fig.add_subplot(2,3,5, projection="3d")
        vr.plotstate_scatter("end x", "end y", "end z", c="end rho",
                             axesequal=True, axes=ax)

        ax = fig.add_subplot(2,3,6, projection="3d")
        vr.plotstate_scatter("log end x", "log end y", "log end z",
                             c="log diff phi", axesequal=True, axes=ax)

        plt.show(block=False)

    def test_plotstate_histogram(self):
        vr = self.initandrunsim(1e-4)
        fig = plt.figure(figsize=(30,40))

        ax = fig.add_subplot(2,3,1)
        vr.plotstate_histogram("end phimod", axes=ax)

        ax = fig.add_subplot(2,3,2)
        vr.plotstate_histogram("log end phi", xbins=10, endcond="WALL", axes=ax)

        ax = fig.add_subplot(2,3,3)
        vr.plotstate_histogram("end ekin", xbins=np.linspace(0,4e6,100),
                               logscale=True, weight=True, axes=ax)

        ax = fig.add_subplot(2,3,4)
        vr.plotstate_histogram("end phimod", "end thetamod", axes=ax)

        ax = fig.add_subplot(2,3,5)
        vr.plotstate_histogram("log end phi", "log end theta", endcond="WALL",
                               axes=ax)

        ax = fig.add_subplot(2,3,6)
        vr.plotstate_histogram("end phimod", "end thetamod", logscale=True,
                               weight=True, axes=ax)

        plt.show(block=False)

    def test_plotorbit_trajectory(self):
        vr = self.initandrunsim(1e-4)
        fig = plt.figure(figsize=(30,40))

        ax = fig.add_subplot(2,3,1)
        vr.plotorbit_trajectory("r", "z",
                                axesequal=True, axes=ax)

        ax = fig.add_subplot(2,3,2)
        vr.plotorbit_trajectory("mileage", "reldiff ekin", c="rho",
                                axesequal=False, axes=ax)

        ax = fig.add_subplot(2,3,3)
        vr.plotorbit_trajectory("log mileage", "log reldiff ekin",
                                c="log rho",
                                axesequal=False, axes=ax)

        ax = fig.add_subplot(2,3,4, projection="3d")
        vr.plotorbit_trajectory("x", "y", "z",
                                axesequal=True, axes=ax)

        ax = fig.add_subplot(2,3,5, projection="3d")
        vr.plotorbit_trajectory("x", "y", "z", c="diff ekin",
                                axesequal=True, axes=ax)

        ax = fig.add_subplot(2,3,6, projection="3d")
        vr.plotorbit_trajectory("log x", "log y", "log z", c="log diff ekin",
                                axesequal=True, axes=ax)

        plt.show(block=False)

class TestEnergyEdgeUnits(unittest.TestCase):
    def test_equivalent_energy_grids(self):
        from a5py.ascot5io.dist import Dist, DistData

        mass = 2 * unyt.amu
        momentum = 1e6 * unyt.amu * unyt.m / unyt.s
        histogram = np.array([[1, 3], [2, 4]]) * unyt.particles
        dist = DistData(histogram, ppar=np.array([-8, 0, 4]) * momentum,
                        pperp=np.array([0, 6, 12]) * momentum)
        edges = np.array([0, 100, 200, 300]) * unyt.keV
        ev_dist = Dist.ppappe2ekinpitch(dist, mass, ekin_edges=edges.to("eV"))
        kev_dist = Dist.ppappe2ekinpitch(dist, mass, ekin_edges=edges)

        ev_counts = ev_dist.histogram().to_value("particles")
        kev_counts = kev_dist.histogram().to_value("particles")
        np.testing.assert_allclose(ev_counts.sum(axis=1), [3., 0., 7.])
        np.testing.assert_allclose(kev_counts, ev_counts)
        np.testing.assert_allclose(
            kev_dist.distribution().to_value("particles/eV"),
            ev_dist.distribution().to_value("particles/eV"))
        self.assertEqual(kev_dist.abscissa_edges("ekin").units, unyt.keV)

class TestExecutableConstants(unittest.TestCase):
    """Python must decode files with the constants of src/consts.h."""

    @staticmethod
    def _header():
        text = (Path(__file__).resolve().parents[2]/"src"/"consts.h").read_text()
        return {name: float(value) for name, value in
                __import__("re").findall(r"#define (CONST_\w+)\s+([-+.\deE]+)", text)}

    def test_physlib_matches_header(self):
        import a5py.physlib as physlib
        header = self._header()
        self.assertEqual(physlib.e.to("C").v, header["CONST_E"])
        self.assertEqual(physlib.m_e.to("kg").v, header["CONST_M_E"])
        self.assertEqual(physlib.eps_0.to("F/m").v, header["CONST_E0"])
        self.assertEqual((1*unyt.amu).to("kg").v, header["CONST_U"])

    def test_ev_round_trip_as_executable_reads_it(self):
        const_e = self._header()["CONST_E"]
        energy = np.array([55e3, 3.5e6]) * unyt.eV
        mu = np.array([1.25e4, 7.5e5]) * unyt.eV / unyt.T
        with tempfile.TemporaryDirectory() as tmp, h5py.File(Path(tmp)/"f.h5", "w") as f:
            fileapi.write_data(f, "energy", energy, energy.shape, "f8", unit="eV")
            fileapi.write_data(f, "mu", mu, mu.shape, "f8", unit="eV/T")
            # src/hdf5io/hdf5_marker.c multiplies the stored eV by CONST_E.
            np.testing.assert_allclose(f["energy"][:]*const_e, energy.to("J").v,
                                       rtol=2e-16, atol=0)
            np.testing.assert_allclose(f["mu"][:]*const_e, mu.to("J/T").v,
                                       rtol=2e-16, atol=0)
            np.testing.assert_allclose(fileapi.read_data(f, "energy").to("J").v,
                                       energy.to("J").v, rtol=2e-16, atol=0)
            np.testing.assert_allclose(fileapi.read_data(f, "mu").to("J/T").v,
                                       mu.to("J/T").v, rtol=2e-16, atol=0)
            # Plain unit strings stay untouched.
            fileapi.write_data(f, "r", np.array([5.5]), (1,), "f8", unit="m")
            self.assertEqual(f["r"][0], 5.5)

if __name__ == '__main__':
    unittest.main()
