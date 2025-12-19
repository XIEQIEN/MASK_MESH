"""
================================================================================
assemble_report.py - 报告生成模块
================================================================================
功能说明：
1. 将各步骤图像和注释组装成流程图
2. 生成PDF报告
3. 生成HTML交互式报告
4. 支持自定义布局和样式

依赖库：PIL/Pillow, matplotlib, jinja2
================================================================================
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def assemble_report(
    sample_id: str,
    steps: List[Dict],
    output_dir: str,
    output_format: str = 'all',
    title: str = None,
    dpi: int = 150
) -> Dict[str, str]:
    """
    组装完整的流程报告
    
    Args:
        sample_id: 样本ID
        steps: 步骤列表（从single_sample_runner返回）
        output_dir: 输出目录
        output_format: 输出格式 ('pdf', 'html', 'png', 'all')
        title: 报告标题
        dpi: 分辨率
        
    Returns:
        生成的文件路径字典
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if title is None:
        title = f"Masked Mesh AutoEncoder 流程可视化\n样本: {sample_id}"
    
    output_files = {}
    
    # 生成流程图PNG
    if output_format in ['png', 'all']:
        png_path = os.path.join(output_dir, f"{sample_id}_流程图.png")
        _create_flowchart(steps, png_path, title, dpi)
        output_files['png'] = png_path
    
    # 生成详细PDF报告
    if output_format in ['pdf', 'all']:
        pdf_path = os.path.join(output_dir, f"{sample_id}_详细报告.pdf")
        _create_pdf_report(steps, pdf_path, title, sample_id, dpi)
        output_files['pdf'] = pdf_path
    
    # 生成HTML报告
    if output_format in ['html', 'all']:
        html_path = os.path.join(output_dir, f"{sample_id}_交互报告.html")
        _create_html_report(steps, html_path, title, sample_id)
        output_files['html'] = html_path
    
    print(f"\n报告已生成:")
    for fmt, path in output_files.items():
        print(f"  [{fmt.upper()}] {path}")
    
    return output_files


def _create_flowchart(
    steps: List[Dict],
    output_path: str,
    title: str,
    dpi: int = 150
) -> None:
    """创建流程图"""
    
    n_steps = len(steps)
    
    # 计算布局
    n_cols = min(4, n_steps)
    n_rows = (n_steps + n_cols - 1) // n_cols
    
    fig_width = n_cols * 5
    fig_height = n_rows * 4 + 2  # 额外空间给标题
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height), dpi=dpi)
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    # 绘制每个步骤
    for idx, step in enumerate(steps):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]
        
        # 清除坐标轴
        ax.axis('off')
        
        # 绘制步骤框
        step_name = step.get('name', f'步骤{idx+1}')
        description = step.get('description', '')
        
        # 如果有图像，显示缩略图
        if step.get('image_paths') and os.path.exists(step['image_paths'][0]):
            try:
                img = Image.open(step['image_paths'][0])
                img.thumbnail((400, 300), Image.LANCZOS)
                ax.imshow(img)
                ax.set_title(f"{idx+1}. {step_name}", fontsize=10, fontweight='bold')
            except Exception as e:
                # 如果无法加载图像，显示文本
                _draw_step_box(ax, step_name, description, step.get('annotations', {}))
        else:
            _draw_step_box(ax, step_name, description, step.get('annotations', {}))
    
    # 隐藏多余的子图
    for idx in range(n_steps, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    # 添加标题
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    
    # 添加时间戳
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    fig.text(0.99, 0.01, f'生成时间: {timestamp}', fontsize=8,
            ha='right', va='bottom', style='italic')
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close(fig)
    
    print(f"流程图已保存: {output_path}")


def _draw_step_box(ax, name: str, description: str, annotations: Dict):
    """绘制步骤框"""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    # 绘制背景框
    bbox = FancyBboxPatch(
        (0.05, 0.05), 0.9, 0.9,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='lightblue',
        edgecolor='navy',
        linewidth=2,
        alpha=0.8
    )
    ax.add_patch(bbox)
    
    # 标题
    ax.text(0.5, 0.85, name, fontsize=12, fontweight='bold',
           ha='center', va='top')
    
    # 描述
    ax.text(0.5, 0.65, description, fontsize=9,
           ha='center', va='top', wrap=True)
    
    # 注释
    if annotations:
        ann_text = '\n'.join([f"{k}: {v}" for k, v in list(annotations.items())[:4]])
        ax.text(0.5, 0.35, ann_text, fontsize=8,
               ha='center', va='top', family='monospace')


def _create_pdf_report(
    steps: List[Dict],
    output_path: str,
    title: str,
    sample_id: str,
    dpi: int = 150
) -> None:
    """创建详细PDF报告"""
    
    from matplotlib.backends.backend_pdf import PdfPages
    
    with PdfPages(output_path) as pdf:
        # 封面页
        fig = plt.figure(figsize=(11.69, 8.27), dpi=dpi)  # A4横向
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        ax.text(0.5, 0.7, title, fontsize=24, fontweight='bold',
               ha='center', va='center', transform=ax.transAxes)
        
        ax.text(0.5, 0.5, f"样本ID: {sample_id}", fontsize=16,
               ha='center', va='center', transform=ax.transAxes)
        
        timestamp = datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')
        ax.text(0.5, 0.35, f"生成时间: {timestamp}", fontsize=12,
               ha='center', va='center', transform=ax.transAxes)
        
        ax.text(0.5, 0.15, "Masked Mesh AutoEncoder\n流程可视化报告",
               fontsize=14, ha='center', va='center', transform=ax.transAxes,
               style='italic')
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
        
        # 目录页
        fig = plt.figure(figsize=(11.69, 8.27), dpi=dpi)
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        ax.text(0.5, 0.95, "目录", fontsize=18, fontweight='bold',
               ha='center', va='top', transform=ax.transAxes)
        
        y_pos = 0.85
        for idx, step in enumerate(steps):
            step_name = step.get('name', f'步骤{idx+1}')
            ax.text(0.1, y_pos, f"{idx+1}. {step_name}",
                   fontsize=12, ha='left', va='top', transform=ax.transAxes)
            y_pos -= 0.05
            if y_pos < 0.1:
                break
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
        
        # 每个步骤一页
        for idx, step in enumerate(steps):
            fig = plt.figure(figsize=(11.69, 8.27), dpi=dpi)
            
            step_name = step.get('name', f'步骤{idx+1}')
            description = step.get('description', '')
            annotations = step.get('annotations', {})
            tensor_info = step.get('tensor_info', {})
            image_paths = step.get('image_paths', [])
            
            # 标题
            fig.suptitle(f"步骤 {idx+1}: {step_name}",
                        fontsize=16, fontweight='bold', y=0.98)
            
            if image_paths and os.path.exists(image_paths[0]):
                # 有图像：图像占主要位置
                ax_img = fig.add_axes([0.05, 0.25, 0.6, 0.65])
                try:
                    img = Image.open(image_paths[0])
                    ax_img.imshow(img)
                    ax_img.axis('off')
                except Exception as e:
                    ax_img.text(0.5, 0.5, '图像加载失败', ha='center', va='center')
                    ax_img.axis('off')
                
                # 侧边信息
                ax_info = fig.add_axes([0.68, 0.25, 0.3, 0.65])
                ax_info.axis('off')
                
                info_text = f"描述:\n{description}\n\n"
                if annotations:
                    info_text += "注释:\n"
                    for k, v in annotations.items():
                        info_text += f"  {k}: {v}\n"
                
                if tensor_info:
                    info_text += "\n张量信息:\n"
                    for name, info in tensor_info.items():
                        if isinstance(info, dict):
                            info_text += f"  {name}: {info.get('形状', info)}\n"
                        else:
                            info_text += f"  {name}: {info}\n"
                
                ax_info.text(0, 1, info_text, fontsize=9,
                            ha='left', va='top', transform=ax_info.transAxes,
                            family='monospace',
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            else:
                # 无图像：文本为主
                ax = fig.add_subplot(111)
                ax.axis('off')
                
                text = f"描述:\n{description}\n\n"
                if annotations:
                    text += "注释:\n"
                    for k, v in annotations.items():
                        text += f"  • {k}: {v}\n"
                
                if tensor_info:
                    text += "\n张量信息:\n"
                    for name, info in tensor_info.items():
                        if isinstance(info, dict):
                            text += f"  • {name}: {info.get('形状', info)}\n"
                
                ax.text(0.5, 0.6, text, fontsize=11,
                       ha='center', va='top', transform=ax.transAxes,
                       family='monospace')
            
            # 页脚
            fig.text(0.5, 0.02, f"第 {idx+3} 页 / 共 {len(steps)+2} 页",
                    fontsize=8, ha='center')
            
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    
    print(f"PDF报告已保存: {output_path}")


def _create_html_report(
    steps: List[Dict],
    output_path: str,
    title: str,
    sample_id: str
) -> None:
    """创建HTML交互式报告"""
    
    html_template = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Microsoft YaHei', 'SimHei', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        header {{
            text-align: center;
            color: white;
            padding: 40px 20px;
            margin-bottom: 30px;
        }}
        header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        header p {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        .timeline {{
            position: relative;
            padding: 20px 0;
        }}
        .timeline::before {{
            content: '';
            position: absolute;
            left: 50%;
            transform: translateX(-50%);
            width: 4px;
            height: 100%;
            background: rgba(255,255,255,0.3);
            border-radius: 2px;
        }}
        .step {{
            display: flex;
            justify-content: center;
            align-items: center;
            margin-bottom: 40px;
            position: relative;
        }}
        .step:nth-child(odd) .step-content {{
            margin-right: 60px;
            text-align: right;
        }}
        .step:nth-child(even) .step-content {{
            margin-left: 60px;
            text-align: left;
            flex-direction: row-reverse;
        }}
        .step-number {{
            width: 50px;
            height: 50px;
            background: white;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.5em;
            font-weight: bold;
            color: #667eea;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            z-index: 1;
        }}
        .step-content {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            max-width: 600px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            transition: transform 0.3s ease;
        }}
        .step-content:hover {{
            transform: translateY(-5px);
        }}
        .step-content h3 {{
            color: #333;
            margin-bottom: 15px;
            font-size: 1.3em;
        }}
        .step-content p {{
            color: #666;
            line-height: 1.6;
            margin-bottom: 15px;
        }}
        .step-image {{
            max-width: 100%;
            border-radius: 10px;
            margin: 15px 0;
            cursor: pointer;
            transition: transform 0.3s ease;
        }}
        .step-image:hover {{
            transform: scale(1.02);
        }}
        .annotations {{
            background: #f8f9fa;
            border-radius: 8px;
            padding: 15px;
            margin-top: 15px;
        }}
        .annotations h4 {{
            color: #667eea;
            margin-bottom: 10px;
            font-size: 1em;
        }}
        .annotations ul {{
            list-style: none;
        }}
        .annotations li {{
            padding: 5px 0;
            border-bottom: 1px solid #eee;
            font-size: 0.9em;
        }}
        .annotations li:last-child {{
            border-bottom: none;
        }}
        .tensor-info {{
            background: #e8f4f8;
            border-radius: 8px;
            padding: 15px;
            margin-top: 10px;
            font-family: 'Consolas', monospace;
            font-size: 0.85em;
        }}
        footer {{
            text-align: center;
            color: white;
            padding: 30px;
            opacity: 0.8;
        }}
        /* 图片模态框 */
        .modal {{
            display: none;
            position: fixed;
            z-index: 1000;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0,0,0,0.9);
        }}
        .modal-content {{
            margin: auto;
            display: block;
            max-width: 90%;
            max-height: 90%;
            margin-top: 2%;
        }}
        .close {{
            position: absolute;
            top: 15px;
            right: 35px;
            color: #f1f1f1;
            font-size: 40px;
            font-weight: bold;
            cursor: pointer;
        }}
        @media (max-width: 768px) {{
            .timeline::before {{ left: 30px; }}
            .step {{ flex-direction: column; }}
            .step-content {{ margin: 20px 0 !important; text-align: left !important; }}
            .step-number {{ margin-bottom: 15px; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🧠 {title}</h1>
            <p>样本ID: {sample_id} | 生成时间: {timestamp}</p>
        </header>
        
        <div class="timeline">
            {steps_html}
        </div>
        
        <footer>
            <p>Masked Mesh AutoEncoder 流程可视化报告</p>
            <p>生成于 {timestamp}</p>
        </footer>
    </div>
    
    <!-- 图片模态框 -->
    <div id="imageModal" class="modal" onclick="this.style.display='none'">
        <span class="close">&times;</span>
        <img class="modal-content" id="modalImg">
    </div>
    
    <script>
        function showImage(src) {{
            var modal = document.getElementById('imageModal');
            var modalImg = document.getElementById('modalImg');
            modal.style.display = 'block';
            modalImg.src = src;
        }}
    </script>
</body>
</html>
'''
    
    # 生成步骤HTML
    steps_html = ""
    for idx, step in enumerate(steps):
        step_name = step.get('name', f'步骤{idx+1}')
        description = step.get('description', '')
        annotations = step.get('annotations', {})
        tensor_info = step.get('tensor_info', {})
        image_paths = step.get('image_paths', [])
        
        # 图像HTML
        images_html = ""
        for img_path in image_paths:
            if os.path.exists(img_path):
                # 使用相对路径或复制图像
                rel_path = os.path.basename(img_path)
                images_html += f'<img src="{rel_path}" class="step-image" onclick="showImage(this.src)" alt="{step_name}">'
        
        # 注释HTML
        annotations_html = ""
        if annotations:
            annotations_html = '<div class="annotations"><h4>📊 详细信息</h4><ul>'
            for k, v in annotations.items():
                annotations_html += f'<li><strong>{k}:</strong> {v}</li>'
            annotations_html += '</ul></div>'
        
        # 张量信息HTML
        tensor_html = ""
        if tensor_info:
            tensor_html = '<div class="tensor-info"><strong>张量信息:</strong><br>'
            for name, info in tensor_info.items():
                if isinstance(info, dict):
                    shape = info.get('形状', str(info))
                    tensor_html += f'{name}: {shape}<br>'
                else:
                    tensor_html += f'{name}: {info}<br>'
            tensor_html += '</div>'
        
        step_html = f'''
        <div class="step">
            <div class="step-number">{idx + 1}</div>
            <div class="step-content">
                <h3>📌 {step_name}</h3>
                <p>{description}</p>
                {images_html}
                {annotations_html}
                {tensor_html}
            </div>
        </div>
        '''
        steps_html += step_html
    
    # 生成完整HTML
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    html_content = html_template.format(
        title=title.replace('\n', ' '),
        sample_id=sample_id,
        timestamp=timestamp,
        steps_html=steps_html
    )
    
    # 写入文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"HTML报告已保存: {output_path}")


def create_summary_page(
    results: Dict,
    output_path: str,
    dpi: int = 150
) -> None:
    """创建摘要页面"""
    
    fig = plt.figure(figsize=(12, 8), dpi=dpi)
    
    # 标题
    fig.suptitle("流程摘要", fontsize=18, fontweight='bold', y=0.98)
    
    # 摘要信息
    ax = fig.add_subplot(111)
    ax.axis('off')
    
    summary = results.get('summary', {})
    config = results.get('config', {})
    
    text = "═" * 50 + "\n"
    text += "          流程执行摘要\n"
    text += "═" * 50 + "\n\n"
    
    text += "【基本信息】\n"
    text += f"  样本路径: {results.get('sample_path', 'N/A')}\n"
    text += f"  执行时间: {results.get('timestamp', 'N/A')}\n\n"
    
    text += "【数据统计】\n"
    for k, v in summary.items():
        text += f"  {k}: {v}\n"
    
    text += "\n【配置参数】\n"
    for k, v in config.items():
        text += f"  {k}: {v}\n"
    
    ax.text(0.5, 0.5, text, fontsize=11,
           ha='center', va='center', transform=ax.transAxes,
           family='monospace',
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close(fig)


if __name__ == '__main__':
    # 测试
    test_steps = [
        {
            'name': '加载数据',
            'description': '从NPZ文件加载网格数据',
            'annotations': {'顶点数': 40962, '面数': 81920},
            'image_paths': []
        },
        {
            'name': '应用Mask',
            'description': '随机遮蔽50%的顶点',
            'annotations': {'Mask比例': '50%', 'Mask顶点数': 20481},
            'image_paths': []
        }
    ]
    
    assemble_report(
        sample_id='test_100206',
        steps=test_steps,
        output_dir='./test_output',
        output_format='html'
    )
