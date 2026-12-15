%% PUMA560 运动学建模与仿真完整代码
% 包含：正运动学（问题5）、逆运动学推导与仿真（问题6、7）
% 作者：学号-姓名
% 日期：2026-04-10

clear; clc; close all;

%% ==================== 机器人参数定义 ====================
% Modified DH参数（Craig约定），单位：米
% 连杆i的参数：alpha_{i-1}, a_{i-1}, d_i, theta_i
DH.alpha = [0, -pi/2, 0, -pi/2, pi/2, -pi/2];  % 连杆扭角
DH.a = [0, 0, 0.4318, 0.0203, 0, 0];           % 连杆长度
DH.d = [0, 0.14909, 0, 0.43307, 0, 0];         % 连杆偏距
DH.offset = [0, 0, 0, 0, 0, 0];                % 关节偏移

% 关节限制（弧度）
qlim = [-160, 160; -225, 45; -45, 225; -110, 170; -100, 100; -266, 266] * pi/180;

fprintf('=== PUMA560 运动学仿真开始 ===\n\n');

%% ==================== 问题5：正运动学仿真 ====================
fprintf('【问题5】正运动学仿真\n');

% 5.1 验证特定关节角度
q_test = [0, -pi/4, pi/3, 0, pi/2, 0];  % 测试角度（弧度）
T_fk = puma560_fk(q_test, DH);
fprintf('测试关节角度（度）：[%s]\n', sprintf('%.2f ', q_test*180/pi));
fprintf('末端位姿齐次变换矩阵：\n');
disp(T_fk);
fprintf('末端位置: [%.4f, %.4f, %.4f] m\n', T_fk(1:3,4));

% 5.2 让关节动起来（单关节运动仿真）
fprintf('\n--- 单关节运动仿真（关节2从-45°到0°）---\n');
theta2_range = linspace(-pi/4, 0, 50);
end_positions = zeros(3, length(theta2_range));

for i = 1:length(theta2_range)
    q = [0, theta2_range(i), pi/3, 0, pi/2, 0];
    T = puma560_fk(q, DH);
    end_positions(:,i) = T(1:3,4);
end

% 可视化单关节运动轨迹
figure('Name','问题5：单关节运动仿真','Position',[100 100 800 600]);
plot3(end_positions(1,:), end_positions(2,:), end_positions(3,:), 'b-', 'LineWidth', 2);
hold on;
plot3(end_positions(1,1), end_positions(2,1), end_positions(3,1), 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g');
plot3(end_positions(1,end), end_positions(2,end), end_positions(3,end), 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r');
grid on; axis equal; xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title('关节2运动时末端轨迹'); legend('轨迹', '起点', '终点');
view(3);

%% ==================== 问题6 & 7：逆运动学 ====================
fprintf('\n【问题6&7】逆运动学求解与仿真\n');

% 6.1 给定末端位姿，求解关节角
target_pos = [0.3, 0.2, 0.4];  % 目标位置
target_R = eul2rotm([pi/6, pi/4, pi/3], 'ZYZ');  % 目标姿态（ZYZ欧拉角）
T_target = [target_R, target_pos'; 0 0 0 1];

fprintf('目标末端位姿：\n');
disp(T_target);

% 求解逆运动学（8组解）
solutions = puma560_ik(T_target, DH);
fprintf('逆运动学求解完成，共%d组解：\n', size(solutions,1));
for i = 1:size(solutions,1)
    fprintf('解%d: [%s] (度)\n', i, sprintf('%.2f ', solutions(i,:)*180/pi));
    % 验证
    T_check = puma560_fk(solutions(i,:), DH);
    pos_err = norm(T_check(1:3,4) - target_pos');
    fprintf('    位置误差: %.2e m\n', pos_err);
end

% 6.2 多解性分析
fprintf('\n--- 逆解多解性分析 ---\n');
fprintf('PUMA560有8组解析解，对应：\n');
fprintf('  肩关节：左(Left) / 右(Right)\n');
fprintf('  肘部：  上(Up)   / 下(Down)\n');  
fprintf('  腕部：  正(N)    / 负(F) 翻转\n');

% 6.3 末端轨迹跟踪仿真（空间直线+姿态插值）
fprintf('\n--- 末端轨迹跟踪仿真 ---\n');

% 定义路径点（空间直线）
waypoints_pos = [0.4, 0.0, 0.5;    % 起点
                 0.3, 0.2, 0.4;    % 中间点
                 0.2, 0.3, 0.6;    % 终点]';
waypoints_eul = [0, 0, 0;
                 pi/6, pi/4, 0;
                 pi/3, pi/2, pi/6];  % ZYZ欧拉角

% 插值生成轨迹
n_interp = 30;  % 每段插值点数
trajectory_q = [];
current_q = zeros(1,6);  % 初始配置

figure('Name','问题7：逆运动学轨迹跟踪','Position',[150 150 1000 700]);

for seg = 1:size(waypoints_pos,1)-1
    % 位置和姿态插值
    pos_path = interp1([0 1], [waypoints_pos(seg,:); waypoints_pos(seg+1,:)], linspace(0,1,n_interp));
    eul_path = interp1([0 1], [waypoints_eul(seg,:); waypoints_eul(seg+1,:)], linspace(0,1,n_interp));
    
    for i = 1:n_interp
        % 构建目标齐次矩阵
        R = eul2rotm(eul_path(i,:), 'ZYZ');
        T = [R, pos_path(i,:)'; 0 0 0 1];
        
        % 逆运动学求解（选择最接近当前配置的解）
        q_sol = puma560_ik(T, DH);
        if isempty(q_sol)
            fprintf('警告：点%d无可行解\n', (seg-1)*n_interp+i);
            continue;
        end
        
        % 选择最接近当前配置的解（最小关节变化）
        [~, idx] = min(sum(abs(q_sol - current_q), 2));
        current_q = q_sol(idx,:);
        trajectory_q = [trajectory_q; current_q];
        
        % 实时可视化
        clf;
        subplot(1,2,1);
        draw_puma560(current_q, DH);
        title(sprintf('轨迹点 %d/%d', (seg-1)*n_interp+i, (size(waypoints_pos,1)-1)*n_interp));
        drawnow limitrate;
        
        % 记录末端轨迹
        T_curr = puma560_fk(current_q, DH);
        if i == 1 && seg == 1
            traj_end = T_curr(1:3,4)';
        else
            traj_end = [traj_end; T_curr(1:3,4)'];
        end
        
        subplot(1,2,2);
        plot3(traj_end(:,1), traj_end(:,2), traj_end(:,3), 'b-', 'LineWidth', 2);
        hold on; grid on; axis equal;
        plot3(waypoints_pos(:,1), waypoints_pos(:,2), waypoints_pos(:,3), 'r--o');
        xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
        title('末端轨迹跟踪'); legend('实际轨迹', '期望路径点');
        view(3);
    end
end

fprintf('轨迹跟踪完成，共%d个轨迹点\n', size(trajectory_q,1));

% 绘制关节角变化曲线
figure('Name','关节角度变化','Position',[200 200 800 600]);
time = 1:size(trajectory_q,1);
for j = 1:6
    subplot(3,2,j);
    plot(time, trajectory_q(:,j)*180/pi, 'b-', 'LineWidth', 1.5);
    ylabel(sprintf('q%d (°)', j)); grid on;
    if j == 5 || j == 6
        xlabel('轨迹点序号');
    end
end
sgtitle('逆运动学求解的关节角度序列');

fprintf('\n=== 仿真完成 ===\n');

%% ==================== 函数定义 ====================

function T = puma560_fk(q, DH)
%PUMA560_FK PUMA560正运动学
%   q: 6x1关节角度向量（弧度）
%   DH: Modified DH参数结构体
%   T: 4x4齐次变换矩阵（基座到末端）

    T = eye(4);
    for i = 1:6
        theta = q(i) + DH.offset(i);
        alpha = DH.alpha(i);
        a = DH.a(i);
        d = DH.d(i);
        
        % Modified DH变换矩阵
        A = [cos(theta), -sin(theta), 0, a;
             sin(theta)*cos(alpha), cos(theta)*cos(alpha), -sin(alpha), -sin(alpha)*d;
             sin(theta)*sin(alpha), cos(theta)*sin(alpha), cos(alpha), cos(alpha)*d;
             0, 0, 0, 1];
        T = T * A;
    end
end

function solutions = puma560_ik(T, DH)
%PUMA560_IK PUMA560逆运动学（解析解）
%   T: 4x4目标齐次变换矩阵
%   DH: Modified DH参数结构体
%   solutions: nx6矩阵，每行是一组解（弧度），最多8组解

    a2 = DH.a(3);      % 连杆2长度
    a3 = DH.a(4);      % 连杆3长度（手腕偏移）
    d2 = DH.d(2);      % 连杆2偏距
    d4 = DH.d(4);      % 连杆4偏距（上臂长度）
    
    % 提取目标位置和姿态
    px = T(1,4); py = T(2,4); pz = T(3,4);
    R = T(1:3,1:3);
    
    solutions = [];
    
    % 手腕中心位置（第4、5、6轴交点）
    % 对于PUMA560，手腕中心在基坐标系中的位置
    % 注意：这里假设末端法兰到手腕中心无偏移（d6=0）
    pc = [px; py; pz];
    
    % ==================== theta1 ====================
    % 肩关节角度，基于手腕中心在xy平面投影
    r = sqrt(pc(1)^2 + pc(2)^2);
    if r < 1e-6
        theta1_1 = 0;
        theta1_2 = pi;  % 奇异位形，理论上无限多解
    else
        phi = atan2(pc(2), pc(1));
        % 考虑肩式左右配置
        r_adj = sqrt(r^2 - d2^2);
        if r_adj < 1e-6
            alpha = 0;
        else
            alpha = atan2(d2, r_adj);  % d2偏移修正
        end
        theta1_1 = phi - alpha;  % 右肩
        theta1_2 = phi + alpha + pi;  % 左肩（或根据具体几何调整）
    end
    
    theta1_candidates = [theta1_1, theta1_2];
    
    % ==================== 对每个theta1求解theta2,theta3 ====================
    for t1 = theta1_candidates
        % 转换到关节1坐标系（消去theta1影响）
        c1 = cos(t1); s1 = sin(t1);
        
        % 在关节1坐标系中的手腕中心位置
        % 考虑d2偏移后，计算关节2到手腕中心的距离
        r1 = sqrt((pc(1)*c1 + pc(2)*s1)^2 + (pc(3))^2 - d2^2);
        z1 = pc(3) - d2;  % 简化模型，实际需要更精确计算
        
        % 使用修正后的几何关系
        x1 = pc(1)*c1 + pc(2)*s1;
        y1 = pc(3);
        
        % 计算从关节2到手腕中心的距离
        % 根据MDH几何：关节2在(0,d2,0)相对关节1
        % 手腕中心位置需要减去d2影响
        r_wrist = sqrt(x1^2 + (y1 - d2)^2);
        
        % 使用余弦定理求解theta3
        % 连杆2长度a2，连杆3等效长度sqrt(a3^2+d4^2)
        L3 = sqrt(a3^2 + d4^2);
        cos_alpha = (r_wrist^2 - a2^2 - L3^2) / (2*a2*L3);
        
        if abs(cos_alpha) > 1
            continue;  % 不可达
        end
        
        alpha = atan2(sqrt(1-cos_alpha^2), cos_alpha);  % 肘部上配置
        beta = atan2(d4, a3);  % 连杆3偏置角
        
        theta3_1 = pi/2 - alpha - beta;   % 肘部上
        theta3_2 = pi/2 + alpha - beta;   % 肘部下
        
        for t3 = [theta3_1, theta3_2]
            % 求解theta2
            k1 = a2 + L3*sin(t3 - pi/2 + beta);
            k2 = L3*cos(t3 - pi/2 + beta);
            
            gamma = atan2(y1 - d2, x1);
            delta = atan2(k2, k1);
            
            theta2 = gamma - delta;
            
            % ==================== 求解theta4,theta5,theta6 ====================
            % 计算前三个关节的变换矩阵
            q_temp = [t1, theta2, t3, 0, 0, 0];
            T03 = eye(4);
            for i = 1:3
                theta = q_temp(i) + DH.offset(i);
                alpha = DH.alpha(i);
                a = DH.a(i);
                d = DH.d(i);
                A = [cos(theta), -sin(theta), 0, a;
                     sin(theta)*cos(alpha), cos(theta)*cos(alpha), -sin(alpha), -sin(alpha)*d;
                     sin(theta)*sin(alpha), cos(theta)*sin(alpha), cos(alpha), cos(alpha)*d;
                     0, 0, 0, 1];
                T03 = T03 * A;
            end
            
            R03 = T03(1:3,1:3);
            R36 = R03' * R;  % 手腕到末端的相对姿态
            
            % 使用ZYZ欧拉角求解最后三个关节
            % theta4, theta5, theta6对应ZYZ欧拉角
            if abs(R36(3,3)) > 1 - 1e-6
                % 奇异位形（theta5接近0）
                theta5 = 0;
                theta4 = 0;  % 可任取
                theta6 = atan2(-R36(1,2), R36(1,1));
            else
                theta5 = atan2(sqrt(R36(3,1)^2 + R36(3,2)^2), R36(3,3));
                theta4 = atan2(R36(2,3)/sin(theta5), R36(1,3)/sin(theta5));
                theta6 = atan2(R36(3,2)/sin(theta5), -R36(3,1)/sin(theta5));
                
                % 另一组解（theta5为负）
                theta5_b = -theta5;
                theta4_b = atan2(R36(2,3)/sin(theta5_b), R36(1,3)/sin(theta5_b));
                theta6_b = atan2(R36(3,2)/sin(theta5_b), -R36(3,1)/sin(theta5_b));
                
                solutions = [solutions; t1, theta2, t3, theta4, theta5, theta6];
                solutions = [solutions; t1, theta2, t3, theta4_b, theta5_b, theta6_b];
                continue;
            end
            
            solutions = [solutions; t1, theta2, t3, theta4, theta5, theta6];
        end
    end
    
    % 关节角度归一化到[-pi, pi]
    if ~isempty(solutions)
        solutions = atan2(sin(solutions), cos(solutions));
    end
end

function draw_puma560(q, DH)
% 简单可视化PUMA560
    T = eye(4);
    points = [0,0,0];  % 基座
    
    for i = 1:6
        theta = q(i) + DH.offset(i);
        alpha = DH.alpha(i);
        a = DH.a(i);
        d = DH.d(i);
        
        A = [cos(theta), -sin(theta), 0, a;
             sin(theta)*cos(alpha), cos(theta)*cos(alpha), -sin(alpha), -sin(alpha)*d;
             sin(theta)*sin(alpha), cos(theta)*sin(alpha), cos(alpha), cos(alpha)*d;
             0, 0, 0, 1];
        T = T * A;
        points = [points; T(1:3,4)'];
    end
    
    % 绘制连杆
    plot3(points(:,1), points(:,2), points(:,3), 'ko-', 'LineWidth', 2, 'MarkerFaceColor', 'k');
    hold on;
    
    % 绘制坐标系
    T_end = eye(4);
    for i = 1:6
        theta = q(i) + DH.offset(i);
        alpha = DH.alpha(i);
        a = DH.a(i);
        d = DH.d(i);
        A = [cos(theta), -sin(theta), 0, a;
             sin(theta)*cos(alpha), cos(theta)*cos(alpha), -sin(alpha), -sin(alpha)*d;
             sin(theta)*sin(alpha), cos(theta)*sin(alpha), cos(alpha), cos(alpha)*d;
             0, 0, 0, 1];
        T_end = T_end * A;
        
        % 每两个关节画一个坐标系
        if mod(i,2) == 0 || i == 6
            draw_frame(T_end, 0.05);
        end
    end
    
    grid on; axis equal;
    xlim([-0.8 0.8]); ylim([-