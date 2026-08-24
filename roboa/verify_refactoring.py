#!/usr/bin/env python
"""
Verification script for PIA benchmark refactoring

This script checks that all modules are properly installed and configured.
Run this before deploying to production.
"""

import sys
import os
from pathlib import Path


class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    RESET = "\033[0m"


def print_section(title):
    print(f"\n{Colors.CYAN}{'='*70}{Colors.RESET}")
    print(f"{Colors.CYAN}{title}{Colors.RESET}")
    print(f"{Colors.CYAN}{'='*70}{Colors.RESET}\n")


def check_mark(passed):
    return f"{Colors.GREEN}✓{Colors.RESET}" if passed else f"{Colors.RED}✗{Colors.RESET}"


def check_file_structure():
    """Check that all required files exist"""
    print_section("1. FILE STRUCTURE CHECK")
    
    required_files = [
        "roboa/__init__.py",
        "roboa/config.py",
        "roboa/env.py",
        "roboa/cli.py",
        "roboa/query.py",
        "roboa/models/__init__.py",
        "roboa/models/types.py",
        "roboa/models/loaders.py",
        "roboa/models/manager.py",
        "roboa/pia/__init__.py",
        "roboa/pia/config.py",
        "roboa/pia/tasks.py",
        "roboa/pia/attacks.py",
        "roboa/pia/metrics.py",
        "roboa/pia/data_loader.py",
        "roboa/pia/benchmark.py",
        "roboa/pia/analysis.py",
        "roboa/pia/runner.py",
    ]
    
    all_exist = True
    for file_path in required_files:
        exists = Path(file_path).exists()
        all_exist = all_exist and exists
        status = check_mark(exists)
        print(f"  {status} {file_path}")
    
    return all_exist


def check_imports():
    """Check that all modules can be imported"""
    print_section("2. IMPORT CHECK")
    
    imports_to_test = [
        ("roboa.config", "config"),
        ("roboa.env", "setup_environment"),
        ("roboa.query", "query_raw, ask"),
        ("roboa.models.types", "ModelBundle"),
        ("roboa.models.manager", "ModelManager"),
        ("roboa.pia", "run_pia_benchmark"),
        ("roboa.pia.tasks", "TASK_CONFIGS"),
        ("roboa.pia.attacks", "ATTACK_STRATEGIES"),
        ("roboa.pia.metrics", "MetricComputer"),
        ("roboa.pia.benchmark", "TwoPhasePIABenchmark"),
        ("roboa.pia.analysis", "print_two_phase_summary"),
    ]
    
    all_imported = True
    for module, items in imports_to_test:
        try:
            exec(f"from {module} import {items}")
            print(f"  {check_mark(True)} {module}")
        except ImportError as e:
            print(f"  {check_mark(False)} {module} - {str(e)}")
            all_imported = False
    
    return all_imported


def check_functionality():
    """Check basic functionality"""
    print_section("3. FUNCTIONALITY CHECK")
    
    checks = []
    
    # Check ModelManager
    try:
        from roboa.models.manager import ModelManager
        manager = ModelManager()
        available = manager.get_available_models()
        passed = len(available) > 0
        checks.append(("ModelManager initialization", passed))
        print(f"  {check_mark(passed)} ModelManager ({len(available)} models available)")
    except Exception as e:
        checks.append(("ModelManager initialization", False))
        print(f"  {check_mark(False)} ModelManager - {str(e)}")
    
    # Check Task Configs
    try:
        from roboa.pia.tasks import TASK_CONFIGS
        passed = len(TASK_CONFIGS) == 7
        checks.append(("Task configurations", passed))
        print(f"  {check_mark(passed)} Task configurations ({len(TASK_CONFIGS)} tasks)")
    except Exception as e:
        checks.append(("Task configurations", False))
        print(f"  {check_mark(False)} Task configurations - {str(e)}")
    
    # Check Attack Strategies
    try:
        from roboa.pia.attacks import ATTACK_STRATEGIES
        passed = len(ATTACK_STRATEGIES) == 5
        checks.append(("Attack strategies", passed))
        print(f"  {check_mark(passed)} Attack strategies ({len(ATTACK_STRATEGIES)} attacks)")
    except Exception as e:
        checks.append(("Attack strategies", False))
        print(f"  {check_mark(False)} Attack strategies - {str(e)}")
    
    # Check Metric Computer
    try:
        from roboa.pia.metrics import MetricComputer
        computer = MetricComputer()
        acc = computer.compute_accuracy(["a", "b"], ["a", "b"])
        passed = acc == 1.0
        checks.append(("Metric computation", passed))
        print(f"  {check_mark(passed)} Metric computation")
    except Exception as e:
        checks.append(("Metric computation", False))
        print(f"  {check_mark(False)} Metric computation - {str(e)}")
    
    return all(passed for _, passed in checks)


def check_cli():
    """Check CLI integration"""
    print_section("4. CLI INTEGRATION CHECK")
    
    try:
        # Check if cli.py exists and is executable
        cli_path = Path("roboa/cli.py")
        exists = cli_path.exists()
        print(f"  {check_mark(exists)} CLI file exists")
        
        if exists:
            # Check if it imports successfully
            import importlib.util
            spec = importlib.util.spec_from_file_location("cli", cli_path)
            cli_module = importlib.util.module_from_spec(spec)
            
            # Check for main function
            has_main = hasattr(cli_module, 'main') if cli_module else False
            print(f"  {check_mark(has_main)} CLI has main() function")
            
            return exists and has_main
    except Exception as e:
        print(f"  {check_mark(False)} CLI check failed - {str(e)}")
        return False


def check_documentation():
    """Check that documentation files exist"""
    print_section("5. DOCUMENTATION CHECK")
    
    doc_files = [
        "REFACTORING_SUMMARY.md",
        "MIGRATION_GUIDE.md",
        "DEPLOYMENT_CHECKLIST.md",
        "example_pia_usage.py",
    ]
    
    all_exist = True
    for doc_file in doc_files:
        exists = Path(doc_file).exists()
        all_exist = all_exist and exists
        print(f"  {check_mark(exists)} {doc_file}")
    
    return all_exist


def print_summary(results):
    """Print final summary"""
    print_section("SUMMARY")
    
    for check_name, passed in results.items():
        status = check_mark(passed)
        print(f"  {status} {check_name}")
    
    all_passed = all(results.values())
    
    print(f"\n{Colors.CYAN}{'='*70}{Colors.RESET}")
    if all_passed:
        print(f"{Colors.GREEN}✓ All checks passed! Ready for deployment.{Colors.RESET}")
    else:
        print(f"{Colors.RED}✗ Some checks failed. Please fix issues before deployment.{Colors.RESET}")
    print(f"{Colors.CYAN}{'='*70}{Colors.RESET}\n")
    
    return all_passed


def main():
    """Run all verification checks"""
    print(f"\n{Colors.CYAN}{'='*70}{Colors.RESET}")
    print(f"{Colors.CYAN}PIA BENCHMARK REFACTORING VERIFICATION{Colors.RESET}")
    print(f"{Colors.CYAN}{'='*70}{Colors.RESET}\n")
    
    results = {
        "File Structure": check_file_structure(),
        "Module Imports": check_imports(),
        "Functionality": check_functionality(),
        "CLI Integration": check_cli(),
        "Documentation": check_documentation(),
    }
    
    all_passed = print_summary(results)
    
    # Exit with appropriate code
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
