"""
Test suite for Customer Support Agent & FastAPI
"""

import requests
import json
from typing import Dict
import time
import sys
sys.path.append('.')
from agent_setup import CustomerSupportAgent

# ============================================================================
# TEST CONFIG
# ============================================================================

API_URL = "http://localhost:8000"
TEST_QUERIES = [
    {
        "message": "Where is my order ORD123456?",
        "expected_intent": "shipping",
    },
    {
        "message": "I want to return my item",
        "expected_intent": "return",
    },
    {
        "message": "I was charged twice! This is ridiculous!",
        "expected_intent": "billing",
    },
    {
        "message": "Item is broken and damaged",
        "expected_intent": "product_quality",
    },
    {
        "message": "Can't log into my account",
        "expected_intent": "account",
    },
    {
        "message": "Cancel my subscription immediately!",
        "expected_intent": "cancel",
    },
]


# ============================================================================
# TEST UTILITIES
# ============================================================================

class TestRunner:
    """Test suite runner"""
    
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.results = []
    
    def test_agent_locally(self):
        """Test agent locally without API"""
        print("\n" + "="*70)
        print("LOCAL AGENT TESTS")
        print("="*70)
        
        agent = CustomerSupportAgent()
        
        for i, test in enumerate(TEST_QUERIES, 1):
            print(f"\n[Test {i}] {test['message']}")
            print("-" * 70)
            
            response = agent.process_customer_query(test["message"])
            
            # Check intent
            intent_match = response["intent"] == test["expected_intent"]
            status = "✅ PASS" if intent_match else "❌ FAIL"
            print(f"  Intent: {response['intent']} (expected: {test['expected_intent']}) {status}")
            
            # Check tools used (at least one tool)
            tools_exist = len(response["tools_used"]) > 0
            status = "✅" if tools_exist else "❌"
            print(f"  Tools Used: {response['tools_used']} {status}")
            
            # Check escalation
            print(f"  Escalated: {response['escalated']}")
            print(f"  Confidence: {response['confidence']:.2f}")
            
            # Print response
            print(f"\n  Response: {response['response'][:150]}...")
            
            # Track results
            if intent_match:
                self.passed += 1
            else:
                self.failed += 1
            
            self.results.append({
                "query": test["message"],
                "intent": response["intent"],
                "escalated": response["escalated"],
                "tools_used": response["tools_used"]
            })
    
    def test_api_health(self):
        """Test API health endpoint"""
        print("\n" + "="*70)
        print("API HEALTH CHECK")
        print("="*70)
        
        try:
            response = requests.get(f"{API_URL}/health")
            if response.status_code == 200:
                print(f"✅ API Health: {response.json()['status']}")
                return True
            else:
                print(f"❌ API Health Check Failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Cannot connect to API: {e}")
            print(f"   Ensure FastAPI is running: python main.py")
            return False
    
    def test_api_endpoints(self):
        """Test API endpoints"""
        print("\n" + "="*70)
        print("API ENDPOINT TESTS")
        print("="*70)
        
        try:
            # Test health
            print("\n[1] GET /health")
            resp = requests.get(f"{API_URL}/health")
            print(f"  Status: {resp.status_code} ✅" if resp.status_code == 200 else f"  Status: {resp.status_code} ❌")
            
            # Test root
            print("\n[2] GET /")
            resp = requests.get(f"{API_URL}/")
            print(f"  Status: {resp.status_code} ✅" if resp.status_code == 200 else f"  Status: {resp.status_code} ❌")
            
            # Test query endpoint
            print("\n[3] POST /query")
            payload = {"message": "Where is my order?"}
            resp = requests.post(f"{API_URL}/query", json=payload)
            print(f"  Status: {resp.status_code} ✅" if resp.status_code == 200 else f"  Status: {resp.status_code} ❌")
            if resp.status_code == 200:
                data = resp.json()
                print(f"  Intent: {data.get('intent')}")
                print(f"  Response: {data.get('response')[:100]}...")
            
            # Test summary
            print("\n[4] GET /summary")
            resp = requests.get(f"{API_URL}/summary")
            print(f"  Status: {resp.status_code} ✅" if resp.status_code == 200 else f"  Status: {resp.status_code} ❌")
            if resp.status_code == 200:
                data = resp.json()
                print(f"  Total Messages: {data.get('total_messages')}")
            
            # Test test endpoint
            print("\n[5] POST /test")
            resp = requests.post(f"{API_URL}/test")
            print(f"  Status: {resp.status_code} ✅" if resp.status_code == 200 else f"  Status: {resp.status_code} ❌")
            if resp.status_code == 200:
                data = resp.json()
                print(f"  Tests Run: {data.get('queries_tested')}")
            
            return True
        
        except Exception as e:
            print(f"❌ API Test Failed: {e}")
            return False
    
    def test_agents_match(self):
        """Verify API agent matches local agent"""
        print("\n" + "="*70)
        print("API vs LOCAL AGENT COMPARISON")
        print("="*70)
        
        try:
            agent = CustomerSupportAgent()
            
            test_msg = "Track my order ORD789012"
            
            # Local response
            local_response = agent.process_customer_query(test_msg)
            print(f"\nLocal Agent")
            print(f"  Intent: {local_response['intent']}")
            print(f"  Escalated: {local_response['escalated']}")
            print(f"  Tools: {local_response['tools_used']}")
            
            # API response
            api_response = requests.post(
                f"{API_URL}/query",
                json={"message": test_msg}
            )
            
            if api_response.status_code == 200:
                api_data = api_response.json()
                print(f"\nAPI Agent")
                print(f"  Intent: {api_data['intent']}")
                print(f"  Escalated: {api_data['escalated']}")
                print(f"  Tools: {api_data['tools_used']}")
                
                # Compare
                match = (
                    local_response["intent"] == api_data["intent"] and
                    local_response["escalated"] == api_data["escalated"]
                )
                
                if match:
                    print("\n✅ Agents match!")
                    return True
                else:
                    print("\n❌ Agents don't match")
                    return False
            else:
                print(f"\n❌ API request failed: {api_response.status_code}")
                return False
        
        except Exception as e:
            print(f"❌ Comparison failed: {e}")
            return False
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        print(f"✅ Passed: {self.passed}")
        print(f"❌ Failed: {self.failed}")
        
        if self.failed == 0:
            print("\n🎉 All tests passed!")
        else:
            print(f"\n⚠️  {self.failed} tests failed")
        
        # Print results table
        if self.results:
            print("\n" + "="*70)
            print("RESULTS TABLE")
            print("="*70)
            print(f"{'Query':<40} {'Intent':<15} {'Escalated':<12} {'Tools':<20}")
            print("-" * 90)
            for r in self.results:
                query = r["query"][:37] + "..." if len(r["query"]) > 40 else r["query"]
                tools = ", ".join(r["tools_used"])[:17] + "..." if len(", ".join(r["tools_used"])) > 20 else ", ".join(r["tools_used"])
                escalated = "Yes" if r["escalated"] else "No"
                print(f"{query:<40} {r['intent']:<15} {escalated:<12} {tools:<20}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import sys
    
    runner = TestRunner()
    
    # Default: run local tests
    if len(sys.argv) == 1:
        print("\n🧪 Running Local Agent Tests...")
        runner.test_agent_locally()
        runner.print_summary()
        
        print("\n\n💡 To test the FastAPI endpoints:")
        print("   1. Start API server in another terminal: python main.py")
        print("   2. Run: python test_agent.py api")
    
    elif sys.argv[1] == "api":
        print("\n🧪 Running API Tests...")
        
        if runner.test_api_health():
            runner.test_api_endpoints()
            runner.test_agents_match()
            print("\n✅ API tests completed!")
        else:
            print("\n❌ API not available. Start with: python main.py")
    
    elif sys.argv[1] == "full":
        print("\n🧪 Running Full Test Suite...")
        runner.test_agent_locally()
        if runner.test_api_health():
            runner.test_api_endpoints()
            runner.test_agents_match()
        runner.print_summary()
    
    else:
        print("Usage:")
        print("  python test_agent.py         - Test local agent")
        print("  python test_agent.py api     - Test API endpoints")
        print("  python test_agent.py full    - Test everything")
