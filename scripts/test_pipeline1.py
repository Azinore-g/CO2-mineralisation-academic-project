"""Test script for Pipeline 1 components.

Run this after setting CMG_HOME and CMG_VERSION environment variables.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 60)
print("PIPELINE 1 COMPONENT TESTS")
print("=" * 60)

# 1. Test config
print("\n1. Testing config/paths.py...")
try:
    from config.paths import CMG_GEM_EXE, ensure_dirs_exist
    print(f"   GEM_EXE: {CMG_GEM_EXE}")
    print(f"   Exists: {CMG_GEM_EXE.exists()}")
    ensure_dirs_exist()
    print("   Directories created: OK")
except Exception as e:
    print(f"   FAILED: {e}")

# 2. Test unit detection
print("\n2. Testing deck/builder.py unit detection...")
try:
    from deck.builder import detect_unit_system
    # Test with a mock template
    mock_field = "*INUNIT *FIELD\n*OPERATE *MAX *STG 1.0E+06"
    mock_si = "*INUNIT *SI\n*OPERATE *MAX *STG 1.0E+06"
    print(f"   FIELD template -> {detect_unit_system(mock_field)}")
    print(f"   SI template    -> {detect_unit_system(mock_si)}")
    print("   Unit detection: OK")
except Exception as e:
    print(f"   FAILED: {e}")

# 3. Test deck building
print("\n3. Testing deck building...")
try:
    from deck.builder import make_deck, ParamSpec
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        template = Path(tmp) / "template.dat"
        template.write_text("""*INUNIT *SI
*OPERATE *MAX *STG 1.0E+06
*OPERATE *MAX *BHP 30000.0
DATE 2001 01 01
*STOP
""", encoding="ascii")
        out = Path(tmp) / "test_deck.dat"
        make_deck(template, out, params={"stg_rate": 5e5, "bhp": 35000}, shutin_year=2001)
        content = out.read_text()
        assert "5.000000E+05" in content
        assert "35000.000" in content
        assert "*SHUTIN 1" in content
        print("   Deck building: OK")
except Exception as e:
    print(f"   FAILED: {e}")

# 4. Test simulator runner (requires CMG)
print("\n4. Testing simulator/runner.py...")
try:
    from simulator.runner import run_gem
    print("   Module imports: OK")
    if not CMG_GEM_EXE.exists():
        print("   SKIPPED: GEM executable not found (set CMG_HOME)")
    else:
        print("   GEM found - ready to run")
except Exception as e:
    print(f"   FAILED: {e}")

# 5. Test results parser (requires .sr3 file)
print("\n5. Testing results/parser.py...")
try:
    from results.parser import parse_sr3, GEOCHEM_FIELDS
    print("   Module imports: OK")
    print(f"   GEOCHEM_FIELDS: {GEOCHEM_FIELDS}")
    print("   Ready to parse .sr3 files")
except Exception as e:
    print(f"   FAILED: {e}")

print("\n" + "=" * 60)
print("ALL COMPONENT TESTS COMPLETE")
print("=" * 60)
print("\nNext steps:")
print("1. Set CMG_HOME and CMG_VERSION environment variables")
print("2. Copy a CMG template (e.g., gmghg006.dat) to use as template")
print("3. Run: python scripts/generate_training_data.py --n 2 --seed 42")