import {Tool, tool} from "@langchain/core/tools"
import {z} from "zod"
import dotenv from "dotenv"
import {
  StateGraph,
  StateSchema,
  MessagesValue,
  ReducedValue,
  type GraphNode,
  type ConditionalEdgeRouter,
  START,
  END,
} from "@langchain/langgraph";
dotenv.config()
import {ChatGoogle} from "@langchain/google"
import { SystemMessage } from "@langchain/core/messages";
import { AIMessage, ToolMessage } from "@langchain/core/messages";
import { HumanMessage } from "@langchain/core/messages";
import { is } from "zod/locales";


// 1. Define tools and model
const LLM=new ChatGoogle({
    model:"gemini-3-flash-preview"
}) 

const multiply=tool(async({a,b}:{a:number,b:number})=>a*b,{
    name:"multiply",
    description:"Multiply two numbers",
    schema:z.object({
        a:z.number().describe("First number"),
        b:z.number().describe("Second number")
    })
})

const add=tool(async({a,b}:{a:number,b:number})=>a+b,{
    name:"add",
    description:"Add two numbers",
    schema:z.object({
        a:z.number().describe("First number"),
        b:z.number().describe("Second number")
    })
})

const divide=tool(async({a,b}:{a:number,b:number})=>a/b,{
    name:"divide",
    description:"Divide two numbers",
    schema:z.object({
        a:z.number().describe("First number"),
        b:z.number().describe("Second number")
    })
})

const subtract=tool(async({a,b}:{a:number,b:number})=>a-b,{
    name:"subtract",
    description:"Subtract two numbers",
    schema:z.object({
        a:z.number().describe("First number"),
        b:z.number().describe("Second number")
    })
})

const tools=[add,multiply,divide,subtract]
const toolByName=Object.fromEntries(tools.map(t=>[t.name,t]))

const llmWithTools=LLM.bindTools(tools)

//2. Define state
//The graph’s state is used to store the messages and the number of LLM calls.

const MessagesState= new StateSchema({
    messages:MessagesValue,
    llmCalls:new ReducedValue(
        z.number().default(0),
        {reducer:(a,b)=>a+b}
    )
})


//3. Define model node
//The model node is used to call the LLM and decide whether to call a tool or not.
const llmCall:GraphNode<typeof MessagesState>= async(state)=>{
    const response=await llmWithTools.invoke([
        new SystemMessage(
      "You are a helpful assistant tasked with performing arithmetic on a set of inputs."
    ),
    ...state.messages,
    
    ])
    return {
        messages:[response],
        llmCalls:1,
    }
}

//4. Define tool node
//The tool node is used to call the tools and return the results.

const toolNode:GraphNode<typeof MessagesState>= async(state)=>{
    const lastMessage=state.messages.at(-1)

    if(lastMessage==null|| !AIMessage.isInstance(lastMessage)){
        return {messages:[]}
    }

    const result:ToolMessage[]=[]

    for(const toolCall of lastMessage.tool_calls??[]){
        const tool=toolByName[toolCall.name]
        const observation = await tool?.invoke(toolCall)
        if (observation) {
            result.push(observation)
        }
    }

    return{messages:result}
}

//5. Define end logic
//The conditional edge function is used to route to the tool node or end based upon whether the LLM made a tool call.

const shouldContinue = (state: typeof MessagesState.State) => {
    const lastMessage=state.messages.at(-1)

    //check if its an Ai before accessing tool_calls
    if(lastMessage==null || !AIMessage.isInstance(lastMessage)){
        return END
    }

    //if the llm makes a tool call then perform an action
    if(lastMessage.tool_calls?.length){
        return "toolNode"
    }
    //otherwise we are don, reply to the usere
    return END


}

//6. Build and compile the agent
//The agent is built using the StateGraph class and compiled using the compile method.

const agent=new StateGraph(MessagesState)
    .addNode("llmCall",llmCall)
    .addNode("toolNode",toolNode)
    .addEdge(START,"llmCall")
    .addConditionalEdges("llmCall",shouldContinue, ["toolNode", END])
    .addEdge("toolNode","llmCall")
    .compile()

//invoke 

const result=await agent.invoke({
    messages:[new HumanMessage("add 3 and 4 also multiply 4 and 3 and divide 9 by 3 and subtract 2 from 1")]

})

for(const message of result.messages){
    console.log(`[${message.type}]: ${message.text}`)
}

