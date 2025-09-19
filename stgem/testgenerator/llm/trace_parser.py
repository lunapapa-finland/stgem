#!/usr/bin/env python3
"""
LLM Trace Parser - Analyzes calls.jsonl trace files from STGEM LLM runs.

Usage:
    python trace_parser.py <path_to_calls.jsonl> [options]

Options:
    --operation <op>  Filter by operation type (e.g., "generate_candidate", "train_policy_update")
    --provider <prov> Filter by provider (e.g., "openai", "mock")
    --summary         Show only a summary of operations
    --errors-only     Show only failed calls
    --raw             Show raw JSON (default: comprehensive detailed view)
    --compact         Show compact view (less detail than default)
    --latest <n>      Show only the latest N calls

Output modes:
    (default)         Comprehensive detailed view with all prompts, payloads, and responses
    --compact         Compact view similar to original format
    --summary         High-level statistics only
    --raw             Raw JSON output
"""

import json
import sys
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional


def load_trace_file(filepath: str) -> List[Dict[str, Any]]:
    """Load and parse JSONL trace file."""
    records = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    records.append(record)
                except json.JSONDecodeError as e:
                    print(f"Warning: Invalid JSON at line {line_num}: {e}", file=sys.stderr)
                    continue
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file: {e}", file=sys.stderr)
        sys.exit(1)
    
    return records


def filter_records(records: List[Dict[str, Any]], 
                   operation: Optional[str] = None,
                   provider: Optional[str] = None,
                   errors_only: bool = False,
                   latest: Optional[int] = None) -> List[Dict[str, Any]]:
    """Filter records based on criteria."""
    filtered = records
    
    if operation:
        filtered = [r for r in filtered if r.get("operation") == operation]
    
    if provider:
        filtered = [r for r in filtered if r.get("provider") == provider]
    
    if errors_only:
        filtered = [r for r in filtered if r.get("error") or r.get("status", 200) != 200]
    
    if latest:
        filtered = sorted(filtered, key=lambda r: r.get("ts", 0))[-latest:]
    
    return filtered


def format_timestamp(ts: float) -> str:
    """Format timestamp as readable string."""
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    except (ValueError, OSError):
        return f"ts={ts}"


def print_summary(records: List[Dict[str, Any]]):
    """Print a summary of the trace records."""
    if not records:
        print("No records found.")
        return
    
    # Count by operation
    operations = {}
    providers = {}
    statuses = {}
    errors = 0
    
    for record in records:
        op = record.get("operation", "unknown")
        operations[op] = operations.get(op, 0) + 1
        
        prov = record.get("provider", "unknown")
        providers[prov] = providers.get(prov, 0) + 1
        
        status = record.get("status", 200)
        statuses[status] = statuses.get(status, 0) + 1
        
        if record.get("error") or status != 200:
            errors += 1
    
    first_ts = min(r.get("ts", 0) for r in records)
    last_ts = max(r.get("ts", 0) for r in records)
    
    print(f"Trace Summary:")
    print(f"  Total calls: {len(records)}")
    print(f"  Time range: {format_timestamp(first_ts)} to {format_timestamp(last_ts)}")
    print(f"  Errors: {errors}")
    print()
    
    print("Operations:")
    for op, count in sorted(operations.items()):
        print(f"  {op}: {count}")
    print()
    
    print("Providers:")
    for prov, count in sorted(providers.items()):
        print(f"  {prov}: {count}")
    print()
    
    print("Status codes:")
    for status, count in sorted(statuses.items()):
        print(f"  {status}: {count}")


def print_compact(records: List[Dict[str, Any]]):
    """Print compact view of records - similar to the original format."""
    if not records:
        print("No records found.")
        return
    
    for i, record in enumerate(records):
        print(f"\n=== Call {i+1}/{len(records)} ===")
        
        # Basic info
        ts = record.get("ts", 0)
        print(f"Timestamp: {format_timestamp(ts)}")
        print(f"Provider: {record.get('provider', 'unknown')}")
        print(f"Model: {record.get('model', 'unknown')}")
        print(f"Operation: {record.get('operation', 'unknown')}")
        print(f"Status: {record.get('status', 'unknown')}")
        
        if record.get("attempt"):
            print(f"Attempt: {record.get('attempt')}")
        
        if record.get("latency_ms") is not None:
            print(f"Latency: {record.get('latency_ms')}ms")
        
        if record.get("error"):
            print(f"ERROR: {record.get('error')}")
        
        # Show task from user payload
        user_payload = record.get("user_payload", {})
        if isinstance(user_payload, dict) and user_payload.get("task"):
            print(f"Task: {user_payload['task']}")
        
        # Show response info
        if record.get("parsed"):
            parsed = record.get("parsed", {})
            if isinstance(parsed, dict):
                schema = parsed.get("$schema")
                if schema:
                    print(f"Response schema: {schema}")
                
                # Show key response fields based on operation
                op = record.get("operation", "")
                if op == "generate_candidate":
                    candidate = parsed.get("candidate_inputs", {})
                    if candidate:
                        print(f"Candidate: {candidate}")
                    est_rob = parsed.get("estimated_robustness")
                    if est_rob is not None:
                        print(f"Estimated robustness: {est_rob}")
                elif op == "train_policy_update":
                    summary = parsed.get("summary")
                    if summary:
                        print(f"Update summary: {summary}")
                    updated_policy = parsed.get("updated_policy", {})
                    if updated_policy:
                        revision = updated_policy.get("revision")
                        if revision is not None:
                            print(f"New policy revision: {revision}")
        
        # Show usage if available
        usage = record.get("usage", {})
        if usage and any(usage.values()):
            total_tokens = usage.get("total_tokens", 0)
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            print(f"Tokens: {prompt_tokens} prompt + {completion_tokens} completion = {total_tokens} total")


def print_detailed(records: List[Dict[str, Any]], raw: bool = False):
    """Print detailed view of records."""
    if not records:
        print("No records found.")
        return
    
    for i, record in enumerate(records):
        print(f"\n{'='*80}")
        print(f"CALL {i+1}/{len(records)}")
        print(f"{'='*80}")
        
        if raw:
            print(json.dumps(record, indent=2, ensure_ascii=False))
        else:
            # === Basic metadata ===
            ts = record.get("ts", 0)
            print(f"Timestamp: {format_timestamp(ts)}")
            print(f"Provider: {record.get('provider', 'unknown')}")
            print(f"Model: {record.get('model', 'unknown')}")
            print(f"Operation: {record.get('operation', 'unknown')}")
            print(f"Status: {record.get('status', 'unknown')}")
            
            if record.get("attempt"):
                print(f"Attempt: {record.get('attempt')}")
            
            if record.get("latency_ms") is not None:
                print(f"Latency: {record.get('latency_ms')}ms")
            
            if record.get("error"):
                print(f"❌ ERROR: {record.get('error')}")
            
            # === System prompt ===
            system_prompt = record.get("system_prompt", "")
            if system_prompt:
                print(f"\n📋 SYSTEM PROMPT:")
                print(f"   {system_prompt}")
            
            # === User payload (comprehensive) ===
            user_payload = record.get("user_payload", {})
            if user_payload:
                print(f"\n📤 USER PAYLOAD:")
                if isinstance(user_payload, dict):
                    # Task
                    task = user_payload.get("task")
                    if task:
                        print(f"   Task: {task}")
                    
                    # Contract
                    contract = user_payload.get("contract", {})
                    if contract:
                        print(f"   Contract: {contract.get('schema', 'unknown')} v{contract.get('version', 'unknown')}")
                    
                    # SUT info (for candidate generation)
                    sut = user_payload.get("sut", {})
                    if sut:
                        print(f"   SUT Info:")
                        inputs = sut.get("inputs", [])
                        if inputs:
                            print(f"     Inputs ({len(inputs)}):")
                            for inp in inputs:
                                name = inp.get("name", "unknown")
                                domain = inp.get("domain", {})
                                min_val = domain.get("min", "?")
                                max_val = domain.get("max", "?")
                                print(f"       - {name}: [{min_val}, {max_val}]")
                        objective = sut.get("objective")
                        if objective:
                            print(f"     Objective: {objective}")
                    
                    # Current policy (for training)
                    current_policy = user_payload.get("current_policy", {})
                    if current_policy:
                        print(f"   Current Policy:")
                        revision = current_policy.get("revision")
                        if revision is not None:
                            print(f"     Revision: {revision}")
                        compat = current_policy.get("compat", {})
                        if compat:
                            input_names = compat.get("input_names", [])
                            dimension = compat.get("dimension")
                            print(f"     Input names: {input_names}")
                            print(f"     Dimension: {dimension}")
                        discipline = current_policy.get("discipline", {})
                        if discipline:
                            print(f"     Discipline settings:")
                            for key, value in discipline.items():
                                if isinstance(value, dict):
                                    print(f"       {key}: {json.dumps(value, separators=(',', ':'))}")
                                else:
                                    print(f"       {key}: {value}")
                    
                    # History (for training)
                    history = user_payload.get("history", [])
                    if history:
                        print(f"   History ({len(history)} entries):")
                        # Show best and worst few entries
                        sorted_history = sorted(history, key=lambda h: h.get("robustness", 0))
                        
                        print(f"     📈 Best (lowest robustness):")
                        for j, entry in enumerate(sorted_history[:3]):
                            inputs = entry.get("inputs", {})
                            robustness = entry.get("robustness", 0)
                            print(f"       {j+1}. inputs={inputs}, robustness={robustness:.6f}")
                        
                        if len(sorted_history) > 6:
                            print(f"       ... ({len(sorted_history) - 6} more entries)")
                        
                        print(f"     📉 Worst (highest robustness):")
                        for j, entry in enumerate(sorted_history[-3:]):
                            inputs = entry.get("inputs", {})
                            robustness = entry.get("robustness", 0)
                            print(f"       {len(sorted_history) - 3 + j + 1}. inputs={inputs}, robustness={robustness:.6f}")
                    
                    # Discipline settings (for candidate generation)
                    discipline = user_payload.get("discipline", {})
                    if discipline and not current_policy:  # Don't duplicate if already shown in policy
                        print(f"   Discipline:")
                        for key, value in discipline.items():
                            if isinstance(value, dict):
                                print(f"     {key}: {json.dumps(value, separators=(',', ':'))}")
                            else:
                                print(f"     {key}: {value}")
                    
                    # Ask/expectations
                    ask = user_payload.get("ask", [])
                    if ask:
                        print(f"   Ask: {ask}")
                    
                    expected_format = user_payload.get("expected_response_format", {})
                    if expected_format:
                        print(f"   Expected response format: {expected_format}")
                    
                    # Any other keys not covered above
                    covered_keys = {"task", "contract", "sut", "current_policy", "history", "discipline", "ask", "expected_response_format"}
                    other_keys = set(user_payload.keys()) - covered_keys
                    if other_keys:
                        print(f"   Other payload data:")
                        for key in sorted(other_keys):
                            value = user_payload[key]
                            if isinstance(value, (dict, list)) and len(str(value)) > 100:
                                print(f"     {key}: {type(value).__name__} ({len(value) if hasattr(value, '__len__') else '?'} items)")
                            else:
                                print(f"     {key}: {value}")
                else:
                    print(f"   Raw payload: {user_payload}")
            
            # === Schema hint ===
            schema_hint = record.get("schema_hint", {})
            if schema_hint:
                print(f"\n🏷️  SCHEMA HINT:")
                print(f"   {schema_hint.get('name', 'unknown')} v{schema_hint.get('version', 'unknown')}")
            
            # === Response ===
            raw_text = record.get("raw_text", "")
            parsed = record.get("parsed")
            
            if raw_text or parsed:
                print(f"\n📥 RESPONSE:")
            
            if parsed:
                print(f"   ✅ Parsed successfully")
                if isinstance(parsed, dict):
                    schema = parsed.get("$schema")
                    version = parsed.get("version")
                    if schema:
                        print(f"   Schema: {schema} v{version or 'unknown'}")
                    
                    # Show key response fields based on operation
                    op = record.get("operation", "")
                    if op == "generate_candidate":
                        candidate = parsed.get("candidate_inputs", {})
                        if candidate:
                            print(f"   🎯 Generated candidate: {candidate}")
                        est_rob = parsed.get("estimated_robustness")
                        if est_rob is not None:
                            print(f"   📊 Estimated robustness: {est_rob}")
                        rationale = parsed.get("rationale")
                        if rationale:
                            print(f"   💭 Rationale: {rationale}")
                    
                    elif op == "train_policy_update":
                        summary = parsed.get("summary")
                        if summary:
                            print(f"   📝 Update summary: {summary}")
                        
                        updated_policy = parsed.get("updated_policy", {})
                        if updated_policy:
                            revision = updated_policy.get("revision")
                            parent_rev = updated_policy.get("parent_revision")
                            created_at = updated_policy.get("created_at")
                            notes = updated_policy.get("notes")
                            print(f"   🔄 New policy revision: {revision} (parent: {parent_rev})")
                            if created_at:
                                print(f"   ⏰ Created: {created_at}")
                            if notes:
                                print(f"   📋 Notes: {notes}")
                            
                            # Show operators if any
                            operators = updated_policy.get("operators", [])
                            if operators:
                                print(f"   ⚙️  Operators ({len(operators)}):")
                                for op_info in operators:
                                    if isinstance(op_info, dict):
                                        op_id = op_info.get("id", "unknown")
                                        weight = op_info.get("weight")
                                        params = op_info.get("params", {})
                                        print(f"     - {op_id} (weight: {weight}): {params}")
                                    else:
                                        print(f"     - {op_info}")
                        
                        discipline_updates = parsed.get("discipline_updates", {})
                        if discipline_updates:
                            print(f"   🎛️  Discipline updates: {discipline_updates}")
                    
                    # Show any other response fields
                    covered_response_keys = {
                        "$schema", "version", "candidate_inputs", "estimated_robustness", "rationale",
                        "summary", "updated_policy", "discipline_updates"
                    }
                    other_response_keys = set(parsed.keys()) - covered_response_keys
                    if other_response_keys:
                        print(f"   Other response data:")
                        for key in sorted(other_response_keys):
                            value = parsed[key]
                            if isinstance(value, (dict, list)) and len(str(value)) > 100:
                                print(f"     {key}: {type(value).__name__} ({len(value) if hasattr(value, '__len__') else '?'} items)")
                            else:
                                print(f"     {key}: {value}")
                
                else:
                    print(f"   Parsed data: {parsed}")
            
            elif raw_text:
                print(f"   ❌ Parse failed - raw response:")
                if len(raw_text) > 500:
                    print(f"   {raw_text[:500]}... (truncated, {len(raw_text)} chars total)")
                else:
                    print(f"   {raw_text}")
            
            # === Usage stats ===
            usage = record.get("usage", {})
            if usage and any(usage.values()):
                print(f"\n📈 TOKEN USAGE:")
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
                total_tokens = usage.get("total_tokens", 0)
                print(f"   Prompt: {prompt_tokens} | Completion: {completion_tokens} | Total: {total_tokens}")
            
            # === Provider metadata ===
            provider_meta = record.get("provider_meta", {})
            if provider_meta:
                print(f"\n🏷️  PROVIDER META:")
                for key, value in provider_meta.items():
                    print(f"   {key}: {value}")


def main():
    parser = ArgumentParser(description="Analyze LLM trace files from STGEM")
    parser.add_argument("trace_file", help="Path to calls.jsonl trace file")
    parser.add_argument("--operation", help="Filter by operation type")
    parser.add_argument("--provider", help="Filter by provider")
    parser.add_argument("--summary", action="store_true", help="Show only summary")
    parser.add_argument("--errors-only", action="store_true", help="Show only failed calls")
    parser.add_argument("--raw", action="store_true", help="Show raw JSON")
    parser.add_argument("--latest", type=int, help="Show only the latest N calls")
    parser.add_argument("--compact", action="store_true", help="Show compact view (less detail)")
    
    args = parser.parse_args()
    
    # Show help for common usage patterns if no options provided
    if len(sys.argv) == 2:  # Just the trace file
        print("💡 Tip: Try these common options:")
        print("   --summary                    # Quick overview")
        print("   --operation train_policy_update  # Policy updates only")  
        print("   --operation generate_candidate   # Candidate generation only")
        print("   --latest 5                   # Most recent 5 calls")
        print("   --compact                    # Less detailed view")
        print("   --raw                        # Raw JSON")
        print("")
    
    # Validate file exists
    if not Path(args.trace_file).is_file():
        print(f"Error: '{args.trace_file}' is not a valid file.", file=sys.stderr)
        sys.exit(1)
    
    # Load and filter records
    records = load_trace_file(args.trace_file)
    if not records:
        print("No valid records found in trace file.")
        sys.exit(0)
    
    filtered_records = filter_records(
        records, 
        operation=args.operation,
        provider=args.provider,
        errors_only=args.errors_only,
        latest=args.latest
    )
    
    if args.summary:
        print_summary(filtered_records)
    elif args.compact:
        print_compact(filtered_records)
    else:
        print_detailed(filtered_records, raw=args.raw)


if __name__ == "__main__":
    main()
