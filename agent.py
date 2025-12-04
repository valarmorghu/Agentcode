import json
import inspect
import os
import re
from string import Template
from typing import List, Callable, Dict, Any, Tuple

from dataclasses import dataclass

import click
from dotenv import load_dotenv
from openai import OpenAI
import platform

from prompt_template import react_system_prompt_template


@dataclass
class Tool:
    """
    描述一个可供 ReActAgent 调用的工具。

    - name: 工具在 <action> JSON 中使用的名字
    - func: 实际执行逻辑的 Python 函数
    - description: 向模型展示的简要说明
    - args_schema: 用于约束参数的简易 JSON Schema（type/properties/required）
    """
    name: str
    func: Callable[..., Any]
    description: str
    args_schema: Dict[str, Any]

    def invoke(self, **kwargs) -> Any:
        """统一的调用入口，使用关键字参数调用底层函数"""
        return self.func(**kwargs)


class ResponseFormatMiddleware:
    """
    用于校验并纠正大模型的响应格式，确保每一步都满足：
    - 必须包含 <thought>...</thought>
    - 要么包含合法的 <final_answer>，要么包含合法的 <action>
    不满足时会自动重试多次。
    """

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries

    def get_next_step(self, messages, call_model, parse_action, tool_used: bool):
        """
        调用模型并解析结果，如果格式不符合要求则重试。
        
        返回 dict：
        - 如果是最终答案：
          { "type": "final", "final_answer": str }
        - 如果需要执行工具：
          { "type": "action", "thought": str, "tool_name": str, "args": list }
        """
        for _ in range(self.max_retries):
            # 调用模型，call_model 会把 assistant 消息自动 append 到 messages
            content = call_model(messages)

            # 1. 必须有 <thought>
            thought_match = re.search(r"<thought>(.*?)</thought>", content, re.DOTALL)
            if not thought_match:
                print("\n\n⚠️ 模型未输出 <thought>，将重试一次。")
                if messages and messages[-1].get("role") == "assistant":
                    messages.pop()
                continue

            thought = thought_match.group(1)
            print(f"\n\n💭 Thought: {thought}")

            # 2. 如果包含 <final_answer>，则必须合法；
            #    且如果当前还没有使用过任何工具，则不允许直接给出最终答案
            if "<final_answer>" in content:
                final_answer = re.search(r"<final_answer>(.*?)</final_answer>", content, re.DOTALL)
                if not final_answer:
                    print("\n\n⚠️ 模型包含 <final_answer> 但格式不正确，将重试一次。")
                    if messages and messages[-1].get("role") == "assistant":
                        messages.pop()
                    continue
                if not tool_used:
                    print("\n\n⚠️ 当前对话尚未执行任何工具调用，但模型尝试直接给出 <final_answer>，将要求其先通过工具完成任务。")
                    if messages and messages[-1].get("role") == "assistant":
                        messages.pop()
                    continue
                return {"type": "final", "final_answer": final_answer.group(1)}

            # 3. 否则必须有 <action>
            action_match = re.search(r"<action>(.*?)</action>", content, re.DOTALL)
            if not action_match:
                print("\n\n⚠️ 模型未输出 <action>，将重试一次。")
                if messages and messages[-1].get("role") == "assistant":
                    messages.pop()
                continue

            action = action_match.group(1)
            tool_name, args = parse_action(action)

            return {
                "type": "action",
                "thought": thought,
                "tool_name": tool_name,
                "args": args,
            }

        # 多次重试失败
        raise RuntimeError("模型多次未输出符合要求的 XML 格式，请检查系统提示或更换模型。")


class ReActAgent:
    def __init__(self, tools: List[Tool], model: str, project_directory: str):
        # 将工具列表转换为 {tool.name: Tool} 的映射，便于通过名字查找
        self.tools: Dict[str, Tool] = {tool.name: tool for tool in tools}
        self.model = model
        self.project_directory = project_directory
        self.client = OpenAI(
            base_url="https://api.deepseek.com",
            api_key=ReActAgent.get_api_key(),
        )
        # 响应格式检查中间件
        self.response_middleware = ResponseFormatMiddleware(max_retries=3)
        # 标记对话过程中是否已经成功执行过至少一次工具调用
        self.tool_used = False

    def run(self, user_input: str):
        messages = [
            {"role": "system", "content": self.render_system_prompt(react_system_prompt_template)},
            {"role": "user", "content": f"<question>{user_input}</question>"}
        ]

        while True:

            # 通过中间件获取下一步动作或最终答案
            step = self.response_middleware.get_next_step(
                messages=messages,
                call_model=self.call_model,
                parse_action=self.parse_action,
                tool_used=self.tool_used,
            )

            if step["type"] == "final":
                return step["final_answer"]

            tool_name = step["tool_name"]
            args: Dict[str, Any] = step["args"]

            arg_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
            print(f"\n\n🔧 Action: {tool_name}({arg_str})")
            # 只有终端命令才需要询问用户，其他的工具直接执行
            should_continue = input(f"\n\n是否继续？（Y/N）") if tool_name == "run_terminal_command" else "y"
            if should_continue.lower() != 'y':
                print("\n\n操作已取消。")
                return "操作被用户取消"

            tool = self.tools[tool_name]
            try:
                observation = tool.invoke(**args)
            except Exception as e:
                observation = f"工具执行错误：{str(e)}"
            else:
                # 只要工具成功调用（无异常抛出），就认为已经使用过工具
                self.tool_used = True
            print(f"\n\n🔍 Observation：{observation}")
            obs_msg = f"<observation>{observation}</observation>"
            messages.append({"role": "user", "content": obs_msg})


    def get_tool_list(self) -> str:
        """生成工具列表字符串，包含函数签名和简要说明"""
        tool_descriptions = []
        for tool in self.tools.values():
            signature = str(inspect.signature(tool.func))
            schema_str = json.dumps(tool.args_schema, ensure_ascii=False)
            tool_descriptions.append(
                f"- {tool.name}{signature}\n  description: {tool.description}\n  args_schema: {schema_str}"
            )
        return "\n".join(tool_descriptions)

    def render_system_prompt(self, system_prompt_template: str) -> str:
        """渲染系统提示模板，替换变量"""
        tool_list = self.get_tool_list()
        file_list = ", ".join(
            os.path.abspath(os.path.join(self.project_directory, f))
            for f in os.listdir(self.project_directory)
        )
        return Template(system_prompt_template).substitute(
            operating_system=self.get_operating_system_name(),
            tool_list=tool_list,
            file_list=file_list
        )

    @staticmethod
    def get_api_key() -> str:
        """Load the API key from an environment variable."""
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("未找到 OPENROUTER_API_KEY 环境变量，请在 .env 文件中设置。")
        return api_key

    def call_model(self, messages):
        print("\n\n正在请求模型，请稍等...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        content = response.choices[0].message.content
        messages.append({"role": "assistant", "content": content})
        return content

    def parse_action(self, action_str: str) -> Tuple[str, Dict[str, Any]]:
        """
        解析 <action> 中的内容。

        现在要求 <action> 内部是一个 JSON 对象，例如：
        <action>{"tool": "write_to_file", "args": {"file_path": "index.html", "content": "<html>..."}}</action>

        返回值：
        - tool_name: 工具名称
        - args: 关键字参数字典，将作为 **kwargs 传给工具
        """
        try:
            payload = json.loads(action_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Action is not valid JSON: {e}\nRaw action: {action_str!r}")

        if not isinstance(payload, dict):
            raise ValueError("Action JSON must be an object with 'tool' and 'args' fields.")

        tool_name = payload.get("tool")
        args = payload.get("args", {})

        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("Action JSON must contain a non-empty string field 'tool'.")

        if not isinstance(args, dict):
            raise ValueError("Action JSON field 'args' must be an object.")

        # 根据 schema 做一些基础校验
        tool = self.tools.get(tool_name)
        if tool is None:
            raise ValueError(f"Unknown tool: {tool_name}")

        schema = tool.args_schema or {}
        required = schema.get("required", [])
        properties = schema.get("properties", {})

        missing = [name for name in required if name not in args]
        if missing:
            raise ValueError(f"Missing required arguments for tool '{tool_name}': {missing}")

        # 简单的类型校验（string/number/integer/boolean/object/array）
        for arg_name, spec in properties.items():
            if arg_name not in args or "type" not in spec:
                continue
            value = args[arg_name]
            expected_type = spec["type"]
            type_ok = True

            if expected_type == "string":
                type_ok = isinstance(value, str)
            elif expected_type == "number":
                type_ok = isinstance(value, (int, float))
            elif expected_type == "integer":
                type_ok = isinstance(value, int)
            elif expected_type == "boolean":
                type_ok = isinstance(value, bool)
            elif expected_type == "object":
                type_ok = isinstance(value, dict)
            elif expected_type == "array":
                type_ok = isinstance(value, list)

            if not type_ok:
                raise ValueError(
                    f"Argument '{arg_name}' for tool '{tool_name}' must be of type '{expected_type}', "
                    f"got {type(value).__name__}"
                )

        return tool_name, args

    def get_operating_system_name(self):
        os_map = {
            "Darwin": "macOS",
            "Windows": "Windows",
            "Linux": "Linux"
        }

        return os_map.get(platform.system(), "Unknown")


def read_file(file_path):
    """用于读取文件内容"""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def write_to_file(file_path, content):
    """
    将指定内容写入指定文件。
    - 如果传入的是相对路径，则默认以前当前工作目录为前缀
    - 自动创建上级文件夹
    """
    # 如果是相对路径，则以前当前工作目录为前缀
    if not os.path.isabs(file_path):
        file_path = os.path.join(os.getcwd(), file_path)

    # 自动创建父级目录（如果不存在）
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content.replace("\\n", "\n"))
    return f"写入成功：{file_path}"

def run_terminal_command(command):
    """用于执行终端命令，返回命令的实际输出（stdout/stderr）"""
    import subprocess
    run_result = subprocess.run(command, shell=True, capture_output=True, text=True)

    if run_result.returncode == 0:
        stdout = (run_result.stdout or "").strip()
        stderr = (run_result.stderr or "").strip()
        if stdout:
            return stdout
        if stderr:
            # 某些命令可能把信息输出到 stderr
            return stderr
        return "命令执行成功（无输出）"
    else:
        stdout = (run_result.stdout or "").strip()
        stderr = (run_result.stderr or "").strip()
        if stderr:
            return f"命令执行失败（code={run_result.returncode}）：{stderr}"
        if stdout:
            return f"命令执行失败（code={run_result.returncode}），输出：\n{stdout}"
        return f"命令执行失败（code={run_result.returncode}，无任何输出）"

@click.command()
@click.argument(
    'project_directory',
    type=click.Path(exists=False, file_okay=False, dir_okay=True),
)
def main(project_directory):
    """
    project_directory 可以是不存在的目录名：
    - 如果目录不存在，则自动创建
    - 然后将当前工作目录切换到该目录
    """
    # 将传入的项目目录转换为绝对路径
    project_dir = os.path.abspath(project_directory)

    # 如果目录不存在，则自动创建
    os.makedirs(project_dir, exist_ok=True)

    # 把当前工作目录切换到项目目录，这样相对路径都会以该目录为前缀
    os.chdir(project_dir)

    tools: List[Tool] = [
        Tool(
            name="read_file",
            func=read_file,
            description="Read the content of a text file at the given path.",
            args_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute or project-relative path to the file to read.",
                    }
                },
                "required": ["file_path"],
            },
        ),
        Tool(
            name="write_to_file",
            func=write_to_file,
            description="Write text content to a file, creating parent directories if needed.",
            args_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute or project-relative path to the file to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "UTF-8 text content to write into the file.",
                    },
                },
                "required": ["file_path", "content"],
            },
        ),
        Tool(
            name="run_terminal_command",
            func=run_terminal_command,
            description="Execute a shell command in the project directory and return its output.",
            args_schema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute (e.g. 'dir' or 'ls').",
                    }
                },
                "required": ["command"],
            },
        ),
    ]

    agent = ReActAgent(tools=tools, model="deepseek-chat", project_directory=project_dir)

    task = input("请输入任务：")

    final_answer = agent.run(task)

    print(f"\n\n✅ Final Answer：{final_answer}")

if __name__ == "__main__":
    main()
