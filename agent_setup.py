"""
LangChain Customer Support Agent
Integrates TinyLlama model with tools for intelligent customer support
"""

import json
from typing import Any, Optional
from datetime import datetime, timedelta
import random

# ============================================================================
# TOOL DEFINITIONS
# ============================================================================

class TicketLookupTool:
    """Search historical support tickets for similar issues"""
    
    def __init__(self):
        # Mock historical tickets database
        self.tickets = [
            {
                "id": "TICK001",
                "category": "Shipping",
                "issue": "Order delayed",
                "solution": "Order was in transit. Provided tracking number and expected delivery date."
            },
            {
                "id": "TICK002",
                "category": "Returns",
                "issue": "Want to return item",
                "solution": "Processed return request. Provided prepaid shipping label and refund timeline."
            },
            {
                "id": "TICK003",
                "category": "Billing",
                "issue": "Wrong amount charged",
                "solution": "Refunded duplicate charge within 24 hours."
            },
            {
                "id": "TICK004",
                "category": "Product Quality",
                "issue": "Item arrived damaged",
                "solution": "Replaced item at no cost with priority shipping."
            },
            {
                "id": "TICK005",
                "category": "Account",
                "issue": "Can't log in",
                "solution": "Reset password and verified account access."
            }
        ]
    
    def search(self, query: str) -> dict:
        """Search tickets by keyword"""
        query_lower = query.lower()
        results = []
        
        for ticket in self.tickets:
            if (query_lower in ticket["category"].lower() or 
                query_lower in ticket["issue"].lower()):
                results.append(ticket)
        
        if not results:
            return {
                "status": "no_results",
                "message": "No similar tickets found",
                "suggestion": "This may be a new issue type"
            }
        
        return {
            "status": "success",
            "count": len(results),
            "tickets": results[:3]  # Top 3 results
        }


class OrderStatusTool:
    """Check real-time order status"""
    
    def __init__(self):
        self.orders = {
            "ORD123456": {
                "status": "In Transit",
                "expected_delivery": "2026-04-05",
                "tracking": "1Z999AA10123456784",
                "carrier": "UPS"
            },
            "ORD789012": {
                "status": "Delivered",
                "delivery_date": "2026-04-02",
                "tracking": "1Z999BB20234567895"
            },
            "ORD345678": {
                "status": "Processing",
                "expected_ship": "2026-04-04"
            }
        }
    
    def get_status(self, order_id: str) -> dict:
        """Get order status"""
        order_id = order_id.upper().strip()
        
        if order_id in self.orders:
            return {
                "status": "found",
                "order_id": order_id,
                "details": self.orders[order_id]
            }
        else:
            return {
                "status": "not_found",
                "message": f"Order {order_id} not found in system"
            }


class EscalationTool:
    """Determine if escalation to human is needed"""
    
    @staticmethod
    def should_escalate(issue_type: str, severity: str, attempts: int = 1) -> dict:
        """Determine escalation decision"""
        escalation_keywords = [
            "angry", "frustrated", "complaint", "legal", "lawsuit",
            "defective", "dangerous", "security", "fraud", "urgent"
        ]
        
        is_escalation_keyword = any(kw in issue_type.lower() for kw in escalation_keywords)
        high_severity = severity.lower() in ["high", "critical", "urgent"]
        multiple_attempts = attempts > 2
        
        if is_escalation_keyword or high_severity or multiple_attempts:
            return {
                "should_escalate": True,
                "reason": "Issue requires specialist attention",
                "queue": "priority_human_support"
            }
        else:
            return {
                "should_escalate": False,
                "reason": "Can be handled automatically"
            }


# ============================================================================
# AGENT CLASS
# ============================================================================

class CustomerSupportAgent:
    """
    Intelligent customer support agent using LangChain-style architecture
    Combines LLM with tools for customer support
    """
    
    def __init__(self, model_name: str = "TinyLlama"):
        """Initialize agent with tools"""
        self.model_name = model_name
        self.ticket_tool = TicketLookupTool()
        self.order_tool = OrderStatusTool()
        self.escalation_tool = EscalationTool()
        self.conversation_history = []
    
    def process_customer_query(self, customer_message: str) -> dict:
        """
        Process customer query through agent pipeline
        
        Pipeline:
        1. Understand query (classify intent)
        2. Decide which tools to use
        3. Use tools to gather information
        4. Generate response
        """
        
        # Step 1: Classify intent
        intent = self._classify_intent(customer_message)
        
        # Step 2: Gather tool context
        tool_results = self._use_tools(customer_message, intent)
        
        # Step 3: Generate response
        response = self._generate_response(customer_message, intent, tool_results)
        
        # Store in conversation history
        self.conversation_history.append({
            "customer": customer_message,
            "agent": response,
            "timestamp": datetime.now().isoformat(),
            "intent": intent,
            "tools_used": tool_results.get("tools_used", [])
        })
        
        return response
    
    def _classify_intent(self, message: str) -> str:
        """Classify customer intent from message"""
        message_lower = message.lower()
        
        # Check if message contains order ID - strong indicator of shipping intent
        if 'ord' in message_lower:
            return "shipping"
        
        intent_map = {
            "shipping": ["where", "order", "tracking", "delivery", "shipped", "arrive", "status", "track"],
            "return": ["return", "refund", "exchange", "back"],
            "billing": ["charge", "price", "cost", "bill", "invoice", "payment"],
            "product_quality": ["broken", "damaged", "defective", "quality", "wrong"],
            "account": ["login", "password", "account", "access", "email"],
            "cancel": ["cancel", "stop", "abort", "void"]
        }
        
        for intent, keywords in intent_map.items():
            if any(kw in message_lower for kw in keywords):
                return intent
        
        return "general_inquiry"
    
    def _use_tools(self, message: str, intent: str) -> dict:
        """Use appropriate tools based on intent"""
        tools_used = []
        tool_results = {}
        
        # PRIORITY: Check for order ID first - use OrderStatusTool immediately
        order_id = self._extract_order_id(message)
        if order_id:
            results = self.order_tool.get_status(order_id)
            tool_results["order_status"] = results
            tools_used.append("OrderStatusTool")
        
        # Use Ticket Lookup for common issues
        if intent in ["shipping", "return", "product_quality"]:
            results = self.ticket_tool.search(message)
            tool_results["similar_tickets"] = results
            tools_used.append("TicketLookup")
        
        # Check if escalation needed
        escalation_decision = self.escalation_tool.should_escalate(
            message, 
            "high" if "problem" in message.lower() else "normal"
        )
        tool_results["escalation"] = escalation_decision
        tools_used.append("EscalationTool")
        
        tool_results["tools_used"] = tools_used
        return tool_results
    
    def _extract_order_id(self, message: str) -> Optional[str]:
        """Extract order ID from message (simple pattern matching)"""
        import re
        match = re.search(r'ORD\d+', message.upper())
        if match:
            return match.group(0)
        return None
    
    def _generate_response(self, customer_message: str, intent: str, tool_results: dict) -> dict:
        """Generate intelligent response based on context"""
        
        response_templates = {
            "shipping": {
                "not_escalate": "Thank you for your inquiry. I can help you track your order. {details}",
                "escalate": "I understand this is urgent. Let me connect you with a specialist right away."
            },
            "return": {
                "not_escalate": "I can help process your return. {details}",
                "escalate": "I see this is important. A specialist will assist you shortly."
            },
            "billing": {
                "not_escalate": "Let me help resolve this billing issue. {details}",
                "escalate": "This requires immediate attention. A specialist is ready to help."
            },
            "product_quality": {
                "not_escalate": "I apologize for the quality issue. {details}",
                "escalate": "We take product quality seriously. A specialist will assist immediately."
            },
            "general_inquiry": {
                "not_escalate": "Thank you for contacting us. {details}",
                "escalate": "This requires specialist attention. Connecting you now."
            }
        }
        
        should_escalate = tool_results.get("escalation", {}).get("should_escalate", False)
        escalation_status = "escalate" if should_escalate else "not_escalate"
        
        base_response = response_templates.get(intent, response_templates["general_inquiry"])
        template = base_response.get(escalation_status)
        
        # Build details
        details = ""
        if "order_status" in tool_results:
            order_response = tool_results["order_status"]
            if order_response["status"] == "found":
                order_info = order_response["details"]
                order_id = order_response.get("order_id", "")
                status = order_info.get('status', 'N/A')
                
                # Build detailed message based on status
                if status == "In Transit":
                    delivery = order_info.get('expected_delivery', 'soon')
                    tracking = order_info.get('tracking', 'N/A')
                    carrier = order_info.get('carrier', 'carrier')
                    details = f"Your order {order_id} is {status}! Expected delivery: {delivery}. Tracking: {tracking} via {carrier}."
                elif status == "Delivered":
                    delivery_date = order_info.get('delivery_date', 'recently')
                    details = f"Great news! Your order {order_id} was {status} on {delivery_date}."
                elif status == "Processing":
                    ship_date = order_info.get('expected_ship', 'shortly')
                    details = f"Your order {order_id} is being {status} and will ship on {ship_date}."
                else:
                    details = f"Your order {order_id} status: {status}."
            else:
                details = order_response.get("message", "Order not found.")
        
        elif "similar_tickets" in tool_results and tool_results["similar_tickets"]["status"] == "success":
            ticket = tool_results["similar_tickets"]["tickets"][0]
            details = f"Based on similar cases, here's what worked: {ticket['solution']}"
        
        response_text = template.format(details=details if details else "How can I help specifically?")
        
        return {
            "response": response_text,
            "intent": intent,
            "escalated": should_escalate,
            "tools_used": tool_results.get("tools_used", []),
            "confidence": 0.85,
            "timestamp": datetime.now().isoformat()
        }
    
    def get_conversation_summary(self) -> dict:
        """Get summary of conversation"""
        return {
            "total_messages": len(self.conversation_history),
            "conversation": self.conversation_history,
            "intents": [msg["intent"] for msg in self.conversation_history]
        }


# ============================================================================
# DEMO / TESTING
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("Customer Support Agent - Demo")
    print("="*70)
    
    # Initialize agent
    agent = CustomerSupportAgent(model_name="TinyLlama")
    
    # Test queries
    test_queries = [
        "Where is my order ORD123456? It should have arrived by now.",
        "I want to return my purchase. Can you help?",
        "I was charged twice! This is a fraud!",
        "My item arrived damaged. What should I do?",
        "I can't log into my account.",
    ]
    
    print("\n📊 Testing Agent with Sample Queries:\n")
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*70}")
        print(f"Query {i}: {query}")
        print(f"{'='*70}")
        
        response = agent.process_customer_query(query)
        
        print(f"\n🤖 Agent Response:")
        print(f"   {response['response']}")
        print(f"\n📋 Details:")
        print(f"   Intent: {response['intent']}")
        print(f"   Escalated: {response['escalated']}")
        print(f"   Tools Used: {', '.join(response['tools_used'])}")
        print(f"   Confidence: {response['confidence']*100:.0f}%")
    
    # Print summary
    print(f"\n{'='*70}")
    print("Conversation Summary")
    print(f"{'='*70}")
    summary = agent.get_conversation_summary()
    print(f"Total Interactions: {summary['total_messages']}")
    print(f"Intents Handled: {set(summary['intents'])}")
    
    print("\n✓ Agent demo complete!")
