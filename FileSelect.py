#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
from pathlib import Path
from typing import Dict, List
import re

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from llm.llm_client import LLMCaller

class HierarchicalFolderSelector:
    """根据用户问题选择最相关的知识库文件，按层级结构读取data_structure.md"""
    
    def __init__(self, knowledge_base_path: str = None):
        """
        初始化文件选择器
        
        Args:
            knowledge_base_path: 知识库根目录路径
        """
        # 使用绝对路径确保能找到知识库目录
        if knowledge_base_path:
            self.knowledge_base_path = knowledge_base_path
        else:
            # 尝试多种可能的路径
            possible_paths = [
                os.path.join(project_root, "knowledge"),
                os.path.abspath(os.path.join(os.getcwd(), "knowledge")),  # 当前工作目录下的knowledge
            ]
            
            self.knowledge_base_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    self.knowledge_base_path = path
                    break
            
            if self.knowledge_base_path is None:
                raise FileNotFoundError("无法找到知识库目录，请指定正确的路径")
        
        self.llm_caller = LLMCaller()
    
    def _load_data_structure(self, md_path: str) -> Dict[str, str]:
        """
        从data_structure.md文件加载结构信息
        
        Args:
            md_path: data_structure.md文件路径
            
        Returns:
            包含文件夹名和描述的字典
        """
        if not os.path.exists(md_path):
            return {}
        
        try:
            with open(md_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 解析data_structure.md文件内容
            structure = {}
            lines = content.split('\n')
            
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                # 修正解析逻辑：查找以'- '开头但不是用途说明的行
                if line.startswith('- ') and not line.startswith('- 用途：'):
                    # 提取项目名（可能是文件夹或文件）
                    item_part = line[2:]  # 去掉 '- '
                    # 移除末尾的'/'（如果是文件夹的话）
                    item_name = item_part.rstrip('/').strip()
                    
                    # 查找下一行的描述
                    if i + 1 < len(lines):
                        next_line = lines[i + 1].strip()
                        if next_line.startswith('- 用途：'):
                            description = next_line.split('- 用途：')[1].strip().rstrip('.')
                            structure[item_name] = description
            
                i += 1
            
            return structure
        except Exception as e:
            print(f"读取data_structure.md文件时出错: {e}")
            return {}
    
    def _load_folder_selection_prompt(self) -> str:
        """从外部文件加载文件夹选择提示词"""
        prompt_file = os.path.join(project_root, "prompts", "folder_selection_prompt.txt")
        
        if os.path.exists(prompt_file):
            with open(prompt_file, 'r', encoding='utf-8') as f:
                prompt_template = f.read()
            return prompt_template
        if not prompt_template:
            assert False, "提示词文件内容为空"  

    def _select_relevant_subfolders(self, question: str, available_folders: Dict[str, str]) -> List[str]:
        """
        根据问题选择相关的子文件夹
        
        Args:
            question: 用户问题
            available_folders: 可用的文件夹及其描述
            
        Returns:
            相关的文件夹名称列表
        """
        if not available_folders:
            return []
        
        # 构建提示词
        folder_list = []
        for folder, desc in available_folders.items():
            folder_list.append(f"- {folder}: {desc}")
        
        # 从外部文件加载系统提示词
        system_prompt = self._load_folder_selection_prompt().format(folder_list='\n'.join(folder_list))
        
        user_prompt = f"用户问题：{question}"
        
        # 调用大模型
        response = self.llm_caller.call_llm(prompt=user_prompt, system_prompt=system_prompt)
        
        if response:
            # 解析响应，提取文件夹名称
            lines = response.strip().split('\n')
            selected_folders = []
            
            for line in lines:
                line = line.strip().strip('"\'')
                # 移除可能的列表标记
                line = re.sub(r'^[-*]\s+', '', line)
                line = re.sub(r'^\d+\.\s+', '', line)
                
                if line and line != "None" and line in available_folders:
                    selected_folders.append(line)
            
            return selected_folders
        
        return []
    
    def _get_all_files_in_folder(self, folder_path: str) -> List[str]:
        """
        获取文件夹中的所有文件路径
        
        Args:
            folder_path: 文件夹路径
            
        Returns:
            文件路径列表
        """
        files = []
        for root, _, filenames in os.walk(folder_path):
            for filename in filenames:
                if filename != "data_structure.md":  # 排除data_structure.md文件
                    file_path = os.path.join(root, filename)
                    files.append(file_path)
        return files
    
    def _load_subfolder_selection_prompt(self) -> str:
        """从外部文件加载子文件夹选择提示词"""
        prompt_file = os.path.join(project_root, "prompts", "subfolder_selection_prompt.txt")
        
        if os.path.exists(prompt_file):
            try:
                with open(prompt_file, 'r', encoding='utf-8') as f:
                    prompt_template = f.read()
                return prompt_template
            except Exception as e:
                print(f"加载子文件夹提示词文件时出错: {e}")
                raise
        else:
            raise FileNotFoundError(f"子文件夹选择提示词文件不存在: {prompt_file}")  
                
    def _select_relevant_files_from_subfolder_md(self, question: str, subfolder_path: str) -> List[str]:
        """
        从子文件夹的data_structure.md中选择相关文件
        
        Args:
            question: 用户问题
            subfolder_path: 子文件夹路径
            
        Returns:
            相关文件路径列表
        """
        subfolder_md_path = os.path.join(subfolder_path, "data_structure.md")
        
        if not os.path.exists(subfolder_md_path):
            # 如果子文件夹没有data_structure.md，则返回该文件夹中的所有文件
            return self._get_all_files_in_folder(subfolder_path)
        
        # 读取子文件夹的data_structure.md
        subfolder_structure = self._load_data_structure(subfolder_md_path)
        
        if not subfolder_structure:
            # 如果解析失败，返回该文件夹中的所有文件
            return self._get_all_files_in_folder(subfolder_path)
        
        # 使用常规的大模型选择逻辑
        # 构建提示词，让大模型从子文件夹的结构中选择相关项
        item_list = []
        for item_name, desc in subfolder_structure.items():
            item_path = os.path.join(subfolder_path, item_name)
            item_list.append(f"- {item_name}: {desc}")
        
        # 从外部文件加载系统提示词
        system_prompt = self._load_subfolder_selection_prompt().format(item_list='\n'.join(item_list))
        
        user_prompt = f"用户问题：{question}"
        
        # 调用大模型
        response = self.llm_caller.call_llm(prompt=user_prompt, system_prompt=system_prompt)
        
        if response:
            # 解析响应，查找相关文件
            lines = response.strip().split('\n')
            selected_files = []
            
            for line in lines:
                line = line.strip().strip('"\'')
                # 移除可能的列表标记
                line = re.sub(r'^[-*]\s+', '', line)
                line = re.sub(r'^\d+\.\s+', '', line)
                
                if line and line != "None":
                    # 检查是否在子文件夹结构中定义的项目
                    if line in subfolder_structure:
                        item_path = os.path.join(subfolder_path, line)
                        if os.path.isdir(item_path):
                            # 如果是子文件夹，获取其中的所有文件
                            selected_files.extend(self._get_all_files_in_folder(item_path))
                        elif os.path.isfile(item_path):
                            # 如果是文件，直接添加
                            selected_files.append(item_path)
            
            # 如果没有找到匹配的结构化项目，尝试通用模糊匹配
            if not selected_files:
                question_lower = question.lower()
                for item_name in subfolder_structure.keys():
                    item_path = os.path.join(subfolder_path, item_name)
                    # 使用通用的模糊匹配逻辑，检查问题和文件名之间的关联
                    item_lower = item_name.lower()
                    # 检查问题中的关键词是否与文件名有某种关联
                    question_keywords = [word for word in question_lower.split() if len(word) > 1]
                    item_keywords = [word for word in item_lower.split() if len(word) > 1]
                    
                    # 如果问题和文件名有共同的关键词，或者有显著的重叠，则认为匹配
                    common_keywords = set(question_keywords) & set(item_keywords)
                    if len(common_keywords) > 0:
                        if os.path.isfile(item_path):
                            selected_files.append(item_path)
                        elif os.path.isdir(item_path):
                            selected_files.extend(self._get_all_files_in_folder(item_path))
                
                # 如果模糊匹配也没有结果，才返回所有文件
                if not selected_files:
                    return self._get_all_files_in_folder(subfolder_path)
            
            return selected_files
        
        # 如果大模型没有返回有效结果，返回该文件夹中的所有文件
        return self._get_all_files_in_folder(subfolder_path)
    
    def select_files_hierarchically(self, question: str) -> List[str]:
        """
        按层级结构选择相关文件
        
        Args:
            question: 用户的问题
            
        Returns:
            相关文件路径列表
        """
        # 1. 读取根目录的data_structure.md
        root_md_path = os.path.join(self.knowledge_base_path, "data_structure.md")
        root_structure = self._load_data_structure(root_md_path)
        
        if not root_structure:
            print("错误：无法读取根目录的data_structure.md文件")
            return []
        
        # 2. 根据问题选择相关的子文件夹
        relevant_subfolders = self._select_relevant_subfolders(question, root_structure)
        
        if not relevant_subfolders:
            print("未找到与问题相关的子文件夹")
            return []
        
        # 3. 对每个选中的子文件夹进行进一步处理
        all_selected_files = []
        
        for subfolder_name in relevant_subfolders:
            subfolder_path = os.path.join(self.knowledge_base_path, subfolder_name)
            
            if os.path.isdir(subfolder_path):
                # 4. 检查子文件夹是否有自己的data_structure.md
                subfolder_files = self._select_relevant_files_from_subfolder_md(question, subfolder_path)
                all_selected_files.extend(subfolder_files)
            elif os.path.isfile(subfolder_path):
                # 如果是文件，直接添加
                all_selected_files.append(subfolder_path)
        
        return all_selected_files


def select_files_by_question(question: str, knowledge_path: str = None) -> List[str]:
    """
    根据问题选择相关知识库文件的便捷函数
    
    Args:
        question: 用户的问题
        knowledge_path: 知识库根目录路径，默认为项目中的knowledge目录
        
    Returns:
        相关文件路径列表
    """
    if knowledge_path is None:
        knowledge_path = os.path.join(project_root, "knowledge")
    
    # 创建文件选择器实例
    selector = HierarchicalFolderSelector(knowledge_base_path=knowledge_path)
    
    # 按层级选择相关文件
    selected_files = selector.select_files_hierarchically(question)
    
    return selected_files