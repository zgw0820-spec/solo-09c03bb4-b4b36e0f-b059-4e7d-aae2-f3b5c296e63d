"""Trimmer / merge / FWD rewrite / relocation consistency tests."""
import unittest

from btfplatform.btf import BytesSource, read_header, BtfIndex
from btfplatform.samplegen import build_demo_kernel, build_valid_ptr_cycle
from btfplatform.resolve import resolve_order, resolve_access
from btfplatform.trimmer import build_merged_btf, export_bundle, check_relocation_consistency
from btfplatform.validator import verify_bytes


SPECS = [
    {"root": "task_struct", "path": ".pid"},
    {"root": "task_struct", "path": ".state"},
    {"root": "task_struct", "path": ".flags"},
    {"root": "task_struct", "path": ".spin"},
    {"root": "task_struct", "path": ".mode"},
    {"root": "task_struct", "path": ".enabled"},
    {"root": "task_struct", "path": ".mm"},
    {"root": "task_struct", "path": ".mm->pgd"},
    {"root": "task_struct", "path": ".mm->mm_count"},
    {"root": "task_struct", "path": ".cred->uid"},
    {"root": "task_struct", "path": ".real_parent"},
    {"root": "task_struct", "path": ".bpf_ctx"},
]


class TrimmerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = BytesSource(build_demo_kernel("a"))
        cls.idx = BtfIndex(cls.src, read_header(cls.src))
        cls.paths = resolve_order(cls.idx, SPECS)

    def test_export_is_valid_and_small(self):
        data, man = build_merged_btf(self.idx, self.paths, kernel_id="t")
        rep = verify_bytes(data)
        self.assertTrue(rep["valid"], rep.get("error"))
        self.assertLess(len(data), 4096)
        self.assertLess(man.exported_type_count, man.original_type_count)

    def test_offsets_and_widths_relocate_identically(self):
        data, _man, cons = export_bundle(self.idx, self.paths, SPECS,
                                         kernel_id="t")
        self.assertTrue(cons["export_valid"])
        self.assertTrue(cons["all_relocations_consistent"],
                        [c["differences"] for c in cons["comparisons"]
                         if not c["match"]])
        # Independently re-resolve key paths on the export.
        src = BytesSource(data)
        eidx = BtfIndex(src, read_header(src))
        expected = {
            ".pid": (32, 0), ".state": (32, 128), ".flags": (32, 160),
            ".spin": (3, 192), ".mode": (5, 195), ".enabled": (1, 200),
            ".mm": (64, 256), ".real_parent": (64, 384),
            ".bpf_ctx": (64, 448),
        }
        for path, (width, bits) in expected.items():
            rp = resolve_access(eidx, "task_struct", path)
            self.assertEqual(rp.terminal["bit_width"], width, path)
            self.assertEqual(rp.terminal["scope_offset_bits"], bits, path)
        pgd = resolve_access(eidx, "task_struct", ".mm->pgd")
        self.assertEqual(pgd.terminal["bit_width"], 64)
        self.assertEqual(pgd.hops[0]["resolved_offset_bits"], 256)

    def test_untraversed_named_ptr_targets_become_fwd(self):
        data, man = build_merged_btf(self.idx, self.paths)
        fwd_names = {f["name"] for f in man.generated_fwds}
        self.assertIn("ctx_struct", fwd_names)   # terminal .bpf_ctx target
        self.assertIn("pgd_struct", fwd_names)   # terminal .mm->pgd target
        rep = verify_bytes(data)
        self.assertEqual(rep["summary"]["kind_counts"].get("FWD"), 2)
        # The full target STRUCT records are gone (only FWD names remain).
        self.assertIn("ctx_struct#16:STRUCT", man.dropped_type_names)
        self.assertIn("pgd_struct#9:STRUCT", man.dropped_type_names)

    def test_unrelated_items_deleted(self):
        data, man = build_merged_btf(self.idx, self.paths)
        self.assertNotIn(b"zz_unrelated_marker", data)
        self.assertNotIn(b"zz_secret_int", data)
        self.assertTrue(any("zz_unrelated_marker" in n
                            for n in man.dropped_type_names))

    def test_ptr_cycle_preserved_in_export(self):
        # The real_parent ring root<->PTR must survive renumbering and the
        # exported image must pass cycle verification.
        data, _man = build_merged_btf(self.idx, self.paths)
        rep = verify_bytes(data)
        self.assertTrue(rep["valid"], rep.get("error"))
        src = BytesSource(data)
        eidx = BtfIndex(src, read_header(src))
        rp = resolve_access(eidx, "task_struct", ".real_parent")
        self.assertEqual(rp.terminal["kind"], "PTR")
        # root still points (via kept member) at a PTR whose target is root
        root = eidx.type(rp.root_id)
        members = eidx.members(root)
        parent_member = next(m for m in members
                             if eidx.name(m.name_off) == "real_parent")
        ptr = eidx.type(parent_member.type_id)
        self.assertEqual(ptr.kind, 2)
        self.assertEqual(ptr.third, rp.root_id)

    def test_merge_union_of_two_probe_orders(self):
        specs1 = [{"root": "task_struct", "path": ".pid"}]
        specs2 = [{"root": "task_struct", "path": ".spin"},
                  {"root": "task_struct", "path": ".mm->pgd"}]
        p1 = resolve_order(self.idx, specs1)
        p2 = resolve_order(self.idx, specs2)
        data, man, cons = export_bundle(self.idx, p1 + p2, specs1 + specs2)
        self.assertTrue(cons["all_relocations_consistent"])
        # root keeps all three accessed members (pid idx0, spin idx4, mm idx7)
        src = BytesSource(data)
        eidx = BtfIndex(src, read_header(src))
        root = next(t for t in (eidx.type(i) for i in range(1, eidx.type_count + 1))
                    if t.kind == 4 and eidx.name(t.name_off) == "task_struct")
        names = {eidx.name(m.name_off) for m in eidx.members(root)}
        self.assertIn("pid", names)
        self.assertIn("spin", names)
        self.assertIn("mm", names)

    def test_simple_ptr_cycle_fixture_export_roundtrip(self):
        src = BytesSource(build_valid_ptr_cycle())
        idx = BtfIndex(src, read_header(src))
        specs = [{"root": "node", "path": ".next"}]
        paths = resolve_order(idx, specs)
        data, man, cons = export_bundle(idx, paths, specs)
        self.assertTrue(cons["all_relocations_consistent"],
                        [c["differences"] for c in cons["comparisons"]
                         if not c["match"]])
        self.assertTrue(verify_bytes(data)["valid"])


if __name__ == "__main__":
    unittest.main()


class TrimmerRegressionTests(unittest.TestCase):
    """Regression coverage for the modifier / shared-target export defects."""

    def _index(self, data):
        from btfplatform.btf import BytesSource, read_header, BtfIndex
        return BtfIndex(BytesSource(data), read_header(BytesSource(data)))

    def test_anonymous_const_composite_export_is_consistent(self):
        from btfplatform.samplegen import build_valid_anon_modifier
        idx = self._index(build_valid_anon_modifier())
        specs = [{"root": "outer", "path": ".x"}]
        rp = resolve_access(idx, "outer", ".x")
        # Resolution reaches x through the anonymous CONST-member composite.
        self.assertEqual(len(rp.hops[0]["anonymous_chain"]), 1)
        data, man, cons = export_bundle(idx, [rp], specs)
        self.assertTrue(cons["all_relocations_consistent"],
                        [c.get("differences") for c in cons["comparisons"]
                         if not c["match"]])
        self.assertTrue(verify_bytes(data)["valid"])
        # The anonymous CONST modifier must survive so the member can be
        # renumbered to the retained inner STRUCT.
        self.assertIn("CONST", verify_bytes(data)["summary"]["kind_counts"])

    def test_shared_ptr_target_uses_traversed_composite_not_duplicate_fwd(self):
        from btfplatform.samplegen import build_valid_shared_ptr_target
        idx = self._index(build_valid_shared_ptr_target())
        specs = [{"root": "root", "path": ".p"},
                 {"root": "root", "path": ".q->x"}]
        paths = [resolve_access(idx, s["root"], s["path"]) for s in specs]
        data, man, cons = export_bundle(idx, paths, specs)
        self.assertTrue(cons["all_relocations_consistent"],
                        [c.get("differences") for c in cons["comparisons"]
                         if not c["match"]])
        self.assertEqual(man.generated_fwds, [])
        eidx = self._index(data)
        names = [eidx.name(eidx.type(i).name_off)
                 for i in range(1, eidx.type_count + 1)]
        # No same-name FWD next to the traversed 'shared' STRUCT.
        self.assertEqual(names.count("shared"), 1)
        self.assertIn("shared", names)

    def test_combined_fwd_and_traversal_keeps_modifier_chain(self):
        # terminal PTR -> CONST -> S plus -> traversal of S: the pointer must
        # keep its CONST chain and point at the traversed composite.
        from btfplatform.btf import BtfWriter
        w = BtfWriter()
        i = w.add_int("int", 32, encoding=1)
        s = w.add_struct("S", [("x", i, 0)], size=4)
        c = w.add_const(s)
        p = w.add_ptr(c)
        q = w.add_ptr(s)
        w.add_struct("root", [("p", p, 0), ("q", q, 8)], size=16)
        idx = self._index(w.serialize())
        specs = [{"root": "root", "path": ".p"},
                 {"root": "root", "path": ".q->x"}]
        paths = [resolve_access(idx, s2["root"], s2["path"]) for s2 in specs]
        data, man, cons = export_bundle(idx, paths, specs)
        self.assertTrue(cons["all_relocations_consistent"])
        self.assertEqual(man.generated_fwds, [])
        # The anonymous CONST modifier survives (kind, not a string name).
        self.assertGreaterEqual(
            verify_bytes(data)["summary"]["kind_counts"].get("CONST", 0), 1)
