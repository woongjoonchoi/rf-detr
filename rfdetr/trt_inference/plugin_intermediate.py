

from loguru import logger

import tensorrt.plugin as trtp
import numpy.typing as npt

import tensorrt as trt
import triton
import triton.language as tl

from typing import Tuple,Union
import numpy as np

import torch
import onnx
import onnx_graphsurgeon as gs

import cupy as cp

import logging

from enum import Enum, auto
import io

import copy
import math 

def GiB(val):
    return val * 1 << 30


def volume(d):
    return np.prod(d)
    


@triton.jit
def fused_qkv_kernel(input_ptr, weight_ptr,  
                    #  q,key_ptr,v,
                    outputs_ptrs,
                     bias_ptr,
                    #  bias_ptr,
                     B: tl.constexpr, H: tl.constexpr, W: tl.constexpr, 
                     dim: tl.constexpr, num_head: tl.constexpr,
                     stride_am:tl.constexpr,stride_bn:tl.constexpr,BLOCK_PER_WINDOW:tl.constexpr,
                     masks:tl.constexpr,  NUM_HEAD_CAL :tl.constexpr,
                    #  # input strides: input shape = (B, H, W, dim)
                    #  stride_b: tl.constexpr, stride_h: tl.constexpr, 
                    #  stride_w: tl.constexpr, stride_d: tl.constexpr,
                    #  # weight strides: weight shape = (dim*num_head, 3*dim*num_head)
                    #  weight_stride_row: tl.constexpr, weight_stride_col: tl.constexpr,
                    #  # output strides: output shape = (3, H, W, B, num_head, dim)
                    #  out_stride_p: tl.constexpr,  # stride for projection (3)
                    #  out_stride_h: tl.constexpr,  # stride for H
                    #  out_stride_w: tl.constexpr,  # stride for W
                    #  out_stride_b: tl.constexpr,  # stride for Batch
                    #  out_stride_head: tl.constexpr,  # stride for num_head
                    #  out_stride_d: tl.constexpr  ,
                    #  BLOCK_SIZE : tl.constexpr ,# BLOCK_SIZE

                     BLOCK_SIZE_M : tl.constexpr , # BLOCK_SIZE,
                     BLOCK_SIZE_N : tl.constexpr , # BLOCK_SIZE
                     BLOCK_SIZE_K : tl.constexpr ,#
                     BATCH_LCM: tl.constexpr,
                     LOOP_COUNT: tl.constexpr,
                     AB_DTYPE : tl.constexpr,
                     LOOP_STAGE : tl.constexpr
                     
                     ):  #
    

    pid = tl.program_id(0)
    

    num_pid_m = B*H*W*num_head//BLOCK_SIZE_M //(NUM_HEAD_CAL)

    num_pid_n = triton.cdiv(dim,dim)
    pid_m= pid//num_pid_n  # pid가 m방향(row)에서 시작점을 0이라했을때 얼마나 떨어져있는지
    pid_n= (pid%num_pid_n)*num_pid_n # broadcast로 더할것이기에 pid_n은 정해진 pid_m에서 얼만큼 col방향으로 떨어져있는지를 나타내면된다.
    
    # head_offset은 연속된 head를 얻는 첫번째 offset이다.

    # (BLOCK_PER_WINDOW*num_head*B//NUM_HEAD_CAL) : query,key,value에 포함된 pid 개수 
    

      # pid_input_m은 실제로 input에 pid가 할당되는게 아니라 pid_m 에 해당하는 input block의 m방향 위치가 어디에 있는지이다.(input에서의 unit도 BLOCK_SIZE_M)
      # (pid_m % (B *num_head* BLOCK_PER_WINDOW//NUM_HEAD_CAL) ) : QKV 중 하나를 시작점으로 둘 때 상대적인 offset 
      #               : qkv를 하나로 묶어서 계산할때의 pid_m과 같은 값을 가지게 한다.
      # (BLOCK_PER_WINDOW)* ( (pid_m % (B *num_head* BLOCK_PER_WINDOW//NUM_HEAD_CAL) )//( num_head* BLOCK_PER_WINDOW//NUM_HEAD_CAL) ) : 
      #   어떤 batch에 해당하는지 

      #  pid_m % BLOCK_PER_WINDOW 
      # :원래는 qkv 시작점을 기준으로 하였으나 , 어차피 B* num_head*BLOCK_PER_WINDOW가 그냥 사라져서 아무 문제 없을듯 하다.
    
    pid_m_offset = pid_m %( ( (BATCH_LCM*H*W)//BLOCK_SIZE_M ) * (num_head//NUM_HEAD_CAL) )
    # 최소공배수 이후에서 pid의 offset.
    batch_offset =0
    # for i in range(BATCH_LCM):e
    for i in tl.static_range(BATCH_LCM):
        if pid_m_offset >= triton.cdiv(H*W*i,BLOCK_SIZE_M) * (num_head //NUM_HEAD_CAL) :
            batch_offset +=1
        else :
            batch_offset=batch_offset
    batch_offset_pid = pid_m_offset - (((H*W*(batch_offset-1) + BLOCK_SIZE_M - 1) ) // BLOCK_SIZE_M ) *  (num_head//NUM_HEAD_CAL)
    # 현재 batch에서  몇번째 pid인지,
    cur_batch_cal_pid = (H*W*batch_offset + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M -  (H*W*(batch_offset-1) + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M
    head_offset = (batch_offset_pid//cur_batch_cal_pid) * NUM_HEAD_CAL
    offset_block=  ( (batch_offset-1) * H*W + BLOCK_SIZE_M - 1) //BLOCK_SIZE_M  + batch_offset_pid % cur_batch_cal_pid
    # offs_mi= (pid_m //( ((BATCH_LCM*H*W) //BLOCK_SIZE_M) * (NUM_HEAD//HEAD_CAL))) *(H*W*BATCH_LCM) + prev_offset_block * H*W + tl.arange(0,BLOCK_SIZE_M)
    offs_mi= (pid_m //( ((BATCH_LCM*H*W) //BLOCK_SIZE_M) * (num_head//NUM_HEAD_CAL))) *(H*W*BATCH_LCM) + offset_block * BLOCK_SIZE_M + tl.arange(0,BLOCK_SIZE_M)
    
    ## aloccate buffer in shared mem .



   
    # pid_input_m 은 input이 변하지 않으므로 변하지 않는다. 
    # (pid_input_m//BLOCK_PER_WINDOW) * H*W : 이전 Batch 크기만큼 더해줌
    # (pid_input_m % BLOCK_PER_WINDOW) *BLOCK_SIZE_M : 몫만큼 더해줌.
   
    # 실제 matrix에서 row방향의 위치(offset)이다.
    offs_k=tl.arange(0,BLOCK_SIZE_K)
    offs_bn=tl.arange(0, BLOCK_SIZE_N)
   
    # pid_input_m은 input이 변하지 않으므로 변하지 않는다.
   
    # pid_inut_m은 input이 변하지 않으므로 offs_mi의 범위도 변하지 않는다. 


    acc_q = tl.zeros((BLOCK_SIZE_M,BLOCK_SIZE_N) ,dtype=tl.float32)
    acc_k = tl.zeros((BLOCK_SIZE_M,BLOCK_SIZE_N) ,dtype=tl.float32)
    acc_v = tl.zeros((BLOCK_SIZE_M,BLOCK_SIZE_N) ,dtype=tl.float32)
    
    input_ptrs = input_ptr + (offs_mi[:,None] )* dim*num_head + (offs_k[None,:] )

    loop_count = tl.cdiv(dim*num_head,BLOCK_SIZE_K)
  

    weight_q_ptrs = weight_ptr  + ( head_offset * dim + offs_bn[: , None]) *stride_bn+ (offs_k[None,:] )
    weight_k_ptrs = weight_ptr  + (dim*num_head + head_offset * dim + offs_bn[: , None]) *stride_bn+ (offs_k[None,:] )
    weight_v_ptrs = weight_ptr  + (dim*num_head*2 + head_offset * dim + offs_bn[: , None]) *stride_bn+ (offs_k[None,:] )
    # head offset이 변화하였다.
    # head offset을 계산할 때 NUM_HEAD_CAL 만큼의 간격으로 커지므로 시작점을 잘 게산해주는듯 하다. 

    

    for k in  tl.range(LOOP_COUNT ,num_stages=LOOP_STAGE):

      inputs= tl.load(input_ptrs)
      weights = tl.load(weight_q_ptrs)
      weights= tl.trans(weights)
      k_weights = tl.load(weight_k_ptrs)
      v_weights= tl.load(weight_v_ptrs)
      k_weights = tl.trans(k_weights)
      v_weights = tl.trans(v_weights)

      acc_q = tl.dot(inputs,weights,acc_q)
      acc_k = tl.dot(inputs,k_weights,acc_k)
      acc_v = tl.dot(inputs,v_weights,acc_v)

      # input_ptrs = input_ptr + offs_mi[:,None] * dim*num_head  + ((offs_k[None,:] )+(k+1) * BLOCK_SIZE_K) % (dim*num_head)
      weight_q_ptrs +=  BLOCK_SIZE_K
      weight_k_ptrs +=  BLOCK_SIZE_K
      weight_v_ptrs +=  BLOCK_SIZE_K
      input_ptrs += BLOCK_SIZE_K



    bias_mask=tl.arange(0,BLOCK_SIZE_N)<num_head*dim

    q_bias =tl.load(bias_ptr  + (head_offset * dim + tl.arange(0,BLOCK_SIZE_N))[None,:] )

    k_bias =tl.load(bias_ptr  + (dim*num_head+head_offset * dim + tl.arange(0,BLOCK_SIZE_N))[None,:] )

    v_bias =tl.load(bias_ptr + (dim*num_head*2+head_offset * dim + tl.arange(0,BLOCK_SIZE_N))[None,:] )

    q_o=(acc_q+q_bias).to(AB_DTYPE)
    k_o=(acc_k+k_bias).to(AB_DTYPE)
    v_o=(acc_v+v_bias).to(AB_DTYPE)

    temp_offs_mo = tl.arange(0,BLOCK_SIZE_M) + offset_block * BLOCK_SIZE_M
    offs_mo = tl.arange(0,BLOCK_SIZE_M)
    HW_boundary = (((offset_block+1) * BLOCK_SIZE_M +H*W-1)//(H*W) ) * (H*W)
    if (offset_block * BLOCK_SIZE_M) //(H*W) < ((offset_block+1) *BLOCK_SIZE_M) //(H*W) and ((offset_block+1) *BLOCK_SIZE_M ) %(BATCH_LCM*H*W) !=0 : 
        HW_boundary = HW_boundary-H*W
    # HW_boundary : 현재 BLock이 범위가 H*W(Batch) 기준으로 잘릴 때의 Batch위치(HW)
    
    
    # exceed_offset=0
    # if batch_offset % BATCH_LCM!=1 :
        # exceed_offset = offset_block*BLOCK_SIZE_M-H*W*( (offset_block*BLOCK_SIZE_M) //(H*W) )
    exceed_offset = offset_block*BLOCK_SIZE_M - ((offset_block*BLOCK_SIZE_M)//(H*W)) * H*W
    
        
    offs_mo = tl.where(temp_offs_mo<HW_boundary,offs_mo,offs_mo+H*W*(num_head-1) )
    
    offs_mo = (pid_m //( ((BATCH_LCM*H*W) //BLOCK_SIZE_M) * (num_head//NUM_HEAD_CAL))) *(H*W*BATCH_LCM*num_head)+ (batch_offset-1) * H*W*num_head  +(batch_offset_pid//cur_batch_cal_pid)*(H*W*NUM_HEAD_CAL)  \
      + exceed_offset + offs_mo
    # 실제 matrix에서 row방향의 위치(offset)이다.
    # pid가 NUM_HEAD_CAL 개의 H*W만큼 분배된다.
    # (pid_m//BLOCK_PER_WINDOW) : 얼마만큼의 H*W 를 NUM_HEAD_CAL만큼 처리했는지를 나타낸다 . 
    # (pid_m//BLOCK_PER_WINDOW)*  NUM_HEAD_CAL* H*W : output에서 얼마만큼 처리했는지 
    #  n* H * W : NUM_HEAD_CAL 만큼 H*W를 저장하기 때문에, H*W만큼 loop마다 이동시켜준다. 
    # (pid_m % BLOCK_PER_WINDOW) *BLOCK_SIZE_M : 나머지 BLOCK_M
    
    offs_no = tl.arange(0,BLOCK_SIZE_N)
    for n in range(NUM_HEAD_CAL-1) : 

      offs_no = tl.where(offs_no< H*W*dim*n + dim,offs_no,offs_no-dim+H*W*dim)
      # o_mask = (  offs_mo [:,None] < ( (pid_m//BLOCK_PER_WINDOW) * H*W  +(n+1)* H*W ) ) & (offs_no[None,:] >=  n * dim   and offs_no[None,:] < (n+1) *dim ) 
      # 기존에는 그냥 단순히 H*W 를 더해주었다.
      #  하지만, 실제로는 기준점 보다 H*W를 더 더해주는 것인데, 기준점이 n*H*W이므로 
      #  (n+1) * H * W가 범위제한이 된다. 
      
       

      #  pid가 변해도 offs_mo는 실제 matrix에서 row방향으로의 위치(offset)이다. 

    offs_mo = offs_mo % (B*H*W*num_head)
    q_ptrs = outputs_ptrs+ offs_mo[:,None]*dim + offs_no[None,:]

    tl.store(q_ptrs,q_o)  # output_ptrs의 query 쪽 
    k_ptrs = outputs_ptrs + dim*num_head*H*W*B + offs_mo[:,None]*dim + offs_no[None,:]

    tl.store(k_ptrs,k_o)
    v_ptrs = outputs_ptrs + 2*dim*num_head*H*W*B + offs_mo[:,None]*dim + offs_no[None,:]

    tl.store(v_ptrs,v_o)



@triton.jit
def fused_window_attention_v2(META_INFO,
                        #    inputs_ptr,
                        query_ptr,
                        key_ptr,
                        value_ptr,
                           outputs_ptr,
                           L_ptr,
                           sm_scale,
                           base_ptr,
                           rpb_bias_ptr,
                            current_seed,            
                            prob,         
                           CASE_INFO_NUM : tl.constexpr,
                           PER_BATCH_BLOCKS : tl.constexpr,
                           H : tl.constexpr,
                           W: tl.constexpr,
                           BLOCK_SIZE : tl.constexpr ,
                           DIM : tl.constexpr,
                           NUM_HEADS : tl.constexpr ,
                           WINDOW_W : tl.constexpr ,
                           WINDOW_H : tl.constexpr ,
                           IS_DROPOUT: tl.constexpr ,
                           DTYPE : tl.constexpr
                        #    SCALE : tl.conxtexpr
                            ):

    info_len=7
    
    pid_b_h = tl.program_id(0)
    # batch_offset = pid //(PER_BATCH_BLOCKS*NUM_HEADS)
    batch_offset = pid_b_h //(NUM_HEADS)
    # head_offset = (pid % (PER_BATCH_BLOCKS*NUM_HEADS)) // NUM_HEADS
    head_offset = (pid_b_h % NUM_HEADS)
    # pid_offset = pid % PER_BATCH_BLOCKS
    pid_offset = tl.program_id(1)

    case_num = tl.load(META_INFO+tl.arange(0,1)+0)
    case_num = tl.sum(case_num)
    _base_case_offsets = tl.full((1,) , 1,tl.int32)

    count=0
    num_blocks = tl.sum(tl.full((1,) , 0,tl.int32))
    flag=0
    cur_case = -1  # cur_case : 현재 어떤 case에 속하는지
    cur_base_offsets=-1  # cur_base_offsets : 현재 caes의 base_ptr이 몇개인지 나타내는 base_case를 가리키는 pointer
    cur_case_blocks=-1 # cur_case_blocks : 현재 case에 context당 몇개에 thread block이 할당되는지
    prev_case_num_blocks=-1 # prev_case_num_blocks : 현재 case의 이전 case에 몇개의 thread block이 총 할당되었는지
    cur_base_case= -1 # cur_base_case : 현재 caes의 base_ptr이 몇개인지
    for i in range(case_num) :
        _base_case = tl.load(META_INFO+tl.arange(0,1)+_base_case_offsets)
        loop_count = tl.sum(_base_case)
        _cur_blocks = tl.load(META_INFO+tl.arange(0,1)+_base_case_offsets+1)
        temp_cur_blocks = tl.sum(_cur_blocks)
        if pid_offset < num_blocks + temp_cur_blocks and flag==0 :
            
            cur_case=i
            flag=1
            cur_base_offsets = tl.sum(_base_case_offsets)
            cur_case_blocks=temp_cur_blocks
            prev_case_num_blocks = num_blocks
            cur_base_case = tl.sum(_base_case)
        _base_case_offsets += _base_case * info_len + 2 
        num_blocks +=temp_cur_blocks

    cur_context_length  = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+4))
    cur_pid_offsets = pid_offset - prev_case_num_blocks
    # cur_pid_offsets : 현재 batch의 pid offset에서 이전의 case들을 계산하는 thread block의 개수들을 뺀다.
    cur_case_blocks = cur_case_blocks // cur_context_length # cur_case_block에 case 전체에 할당하는 block수를 저장하였는데, 
    # context당 block수로 변경하기위해서 context로 나눠준다.
    cur_ctx_blocks=0 # cur_ctx_blocks : 현재 case에서 pid를 통해 몇번 째 context에 속하는 지 계산하기 위한 변수이다.
    ctx=-1
    for c in range(cur_context_length) :
        if cur_ctx_blocks <= cur_pid_offsets and cur_pid_offsets <cur_ctx_blocks + cur_case_blocks :
            ctx=c
        cur_ctx_blocks +=cur_case_blocks

    cur_blocks_offset_in_ctx = cur_pid_offsets % cur_case_blocks
   
    _base_h_offset = base_ptr //W 
    _base_w_offset = base_ptr % W

    for b in range(cur_base_case):
        
        #cur_base_region_H  : 현재 base_ptr의 총계산하는 범위의 H
        #cur_base_region
        # _W  : 현재 base_ptr의 총계산하는 범위의 W
        #   위 둘을 곱하면 per_block_영역 * context 수
        #cur_base_H,cur_base_W : 현재 case 의 현재 base의 window의 Height,Width를 나타냄.
        #cur_base_ptr : 현재 base case의 시작 ptr 
        # cur_base_W_offset, cur_base_H_offset : 현재 case, 현재 base에서 여러 context가 있을때 H방향으로 얼만큼,W방향으로 얼만큼인지.
        #                                   : cur_base_H  * H방향에서 몇번째인지 , cur_base_W * W방향에서 몇번째인지.
        cur_base_region_H = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+6))
        cur_base_region_W = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+7))
        cur_base_H = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+2))
        cur_base_W = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+3))
        cur_base_ptr = tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+1)
        cur_base_W_offset = (ctx%(cur_base_region_W//cur_base_W)) * cur_base_W
        cur_base_H_offset  = (ctx //(cur_base_region_W//cur_base_W)) * cur_base_H


        m_i = tl.zeros([BLOCK_SIZE],dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_SIZE],dtype=tl.float32)
        acc = tl.zeros([BLOCK_SIZE,DIM] , dtype=tl.float32)
        _scale = tl.sum(tl.load(sm_scale + tl.arange(0,1) +head_offset))
        qk_scale = _scale * 1.44269504 # 1.44269504 : 1 / log_2(e)  , 계산효율을 위해서 2인 log로 진행.

        offs_mo = tl.arange(0,BLOCK_SIZE) + ((cur_blocks_offset_in_ctx*BLOCK_SIZE)//cur_base_W) * W + (cur_blocks_offset_in_ctx*BLOCK_SIZE)%cur_base_W
        offs_ni = tl.arange(0,DIM)
        offs_no = tl.arange(0,DIM) + DIM*head_offset
        start=(cur_blocks_offset_in_ctx*BLOCK_SIZE)//cur_base_W 
        end = ((cur_blocks_offset_in_ctx+1) * BLOCK_SIZE)//cur_base_W 

        
        for i in range(start+1,end+2) : 
            offs_mo = tl.where(offs_mo<W*(i-1)+cur_base_W,offs_mo,offs_mo+W-cur_base_W)

        # relative_position_bias
        
        rpb_offs_mq = ((((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mo)//W - _base_h_offset) %H + H) %WINDOW_H) * WINDOW_W + (((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mo)%W - _base_w_offset) % W + W )  %WINDOW_W
        
        mo_boundary = min(end*W+((cur_blocks_offset_in_ctx+1) * BLOCK_SIZE) % cur_base_W , (cur_base_H-1)*W + cur_base_W)
        
        mask_o = (offs_mo[:,None] < mo_boundary )& (offs_no[None,:] >=0)
        
        # if mo_boundary == (cur_base_H-1)*W + cur_base_W:
        attn_mask_q = offs_mo < mo_boundary
        
        offs_mo = offs_mo % ((cur_base_H-1)*W + cur_base_W)
        query_ptrs = query_ptr + batch_offset * (H * W * NUM_HEADS) * DIM + head_offset * (H * W) * DIM +  (cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset) * DIM + offs_mo[:,None] * DIM + offs_ni[None,:]
        
 
        q=tl.load(query_ptrs,mask=mask_o,other=0.)
        
        # if DTYPE == tl.float16 :
        #     q=(q * qk_scale).to(tl.float16)
        # else :
        #     q=(q * qk_scale)
        
        for c in range(cur_case_blocks):
            offs_mi = tl.arange(0,BLOCK_SIZE)+ ((c*BLOCK_SIZE)//cur_base_W) * W + (c*BLOCK_SIZE)%cur_base_W
            # offs_mi : input을 block load하기 위해 사용하는 block pointer
            #           : 시작점은 계산하는 window 내에서 현재 block이 시작하는 위치
            #           : 전체 H,W 의 shape에 대하여 현재 blcok이 시작하는 window내 row와 col을 통해 
            #           :  W * row + col 로 offset을 계산한게 된다.
            start=(c*BLOCK_SIZE)//cur_base_W # start :  window내에서 현재 block이 시작하는 position의 row방향 offset
            end = ((c+1) * BLOCK_SIZE)//cur_base_W # end:  window내에서 현재 block이 끝나나는 position의 row방향 offset
            for i in range(start+1,end+2) : 
                offs_mi = tl.where(offs_mi<W*(i-1)+cur_base_W,offs_mi,offs_mi+W-cur_base_W)
            mask_boundary = min(end*W+((c+1)*BLOCK_SIZE) % cur_base_W , (cur_base_H-1)*W + cur_base_W)
            # mask_boudnary :전체 (H,W)를 기준으로  window의 마지막 position offset
            #               : W* row + col 이런식으로 구한다.
            mask_i = (offs_mi[:,None] < mask_boundary) & (offs_ni[None,:]>=0)
            
            attn_mask_k = offs_mi < mask_boundary
            # offs_mi = offs_mi % (mask_boundary)
            # realtive_position ky
            rpb_offs_mk = ((((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mi)//W - _base_h_offset) %H + H) %WINDOW_H) * WINDOW_W + (((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mi)%W - _base_w_offset) % W + W )  %WINDOW_W

            offs_mi = offs_mi % ((cur_base_H-1)*W + cur_base_W)
     
            value_ptrs = value_ptr+ batch_offset * H * W * NUM_HEADS * DIM + head_offset * H * W * DIM + (cur_base_ptr+cur_base_H_offset*W+cur_base_W_offset) * DIM +offs_mi[:,None] * DIM  + offs_ni[None,:]
            key_ptrs = key_ptr+ batch_offset * H * W * NUM_HEADS * DIM + head_offset * H * W * DIM + (cur_base_ptr+cur_base_H_offset*W+cur_base_W_offset) * DIM +offs_mi[:,None] * DIM  + offs_ni[None,:]

            k= tl.load(key_ptrs,mask= mask_i, other=0.)
            v= tl.load(value_ptrs,mask= mask_i, other=0.)



            # --- compute --------

            k=k.trans()
            
            qk = tl.dot(q,k)
            if DTYPE == tl.float16 :
                qk=(qk * qk_scale).to(tl.float16)
            else :
                qk=(qk * qk_scale)

            rpb = tl.load(rpb_bias_ptr + head_offset * (WINDOW_H*WINDOW_W)**2 + rpb_offs_mq[:,None] *(WINDOW_H*WINDOW_W) + rpb_offs_mk[None,:] )
            rpb = rpb * 1.44269504 # scale 1/ln2  
            qk = qk + rpb  
            if mo_boundary == (cur_base_H-1)*W + cur_base_W or c== cur_case_blocks-1 :
                qk = qk + tl.where(attn_mask_q[:,None] & attn_mask_k[None,:] , 0 ,-1.0e6)

            m_i_new = tl.maximum(m_i,tl.max(qk,1))
            
            alpha = tl.math.exp2(m_i - m_i_new)

            p = tl.math.exp2(qk - m_i_new[:,None])

            if IS_DROPOUT :
                dropout_mask = tl.randn(current_seed,rpb_offs_mq[:,None] *(WINDOW_H*WINDOW_W) + rpb_offs_mk[None,:])
                p_keep = dropout_mask > prob
                p= tl.where(p_keep,p/(1-prob) ,0.0)
            
            if DTYPE == tl.float16 :
                p=p.to(tl.float16)
            # tl.device_print("dropout_mask"  ,dropout_mask.type)
            acc = acc*  alpha[:,None]

            acc = tl.dot(p,v,acc)
            # --- update m_i and l_i

            l_i = l_i * alpha + tl.sum(p,1)
            m_i = m_i_new 

        acc = acc/ l_i[:,None]
        L_ptrs = L_ptr +batch_offset * NUM_HEADS * (H*W) + head_offset * (H*W) + (cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset) + offs_mo
        # L_ptrs = L_ptr + batch_offset * head_offset * (H*W) + tl.arange(0,BLOCK_SIZE)                 
        


        tl.store(L_ptrs,m_i + tl.log2(l_i) ,  mask = attn_mask_q)
        O_ptrs = outputs_ptr + batch_offset * (H * W )* NUM_HEADS * DIM + (cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset) * (NUM_HEADS*DIM) + offs_mo[:,None] * (NUM_HEADS*DIM) + offs_no[None,:]

        acc = acc.to(tl.float16)

        tl.store(O_ptrs,acc,mask= mask_o)
        
        
    pass


@triton.jit
def fused_window_attention(META_INFO,
                        #    inputs_ptr,
                        query_ptr,
                        key_ptr,
                        value_ptr,
                           outputs_ptr,
                           L_ptr,
                           sm_scale,
                           base_ptr,
                           rpb_bias_ptr,
                            current_seed,            
                            prob,         
                           CASE_INFO_NUM : tl.constexpr,
                           PER_BATCH_BLOCKS : tl.constexpr,
                           H : tl.constexpr,
                           W: tl.constexpr,
                           BLOCK_SIZE : tl.constexpr ,
                           DIM : tl.constexpr,
                           NUM_HEADS : tl.constexpr ,
                           WINDOW_W : tl.constexpr ,
                           WINDOW_H : tl.constexpr ,
                           IS_DROPOUT: tl.constexpr ,
                           DTYPE : tl.constexpr
                        #    SCALE : tl.conxtexpr
                            ):

    info_len=7
    
    pid_b_h = tl.program_id(0)
    # batch_offset = pid //(PER_BATCH_BLOCKS*NUM_HEADS)
    batch_offset = pid_b_h //(NUM_HEADS)
    # head_offset = (pid % (PER_BATCH_BLOCKS*NUM_HEADS)) // NUM_HEADS
    head_offset = (pid_b_h % NUM_HEADS)
    # pid_offset = pid % PER_BATCH_BLOCKS
    pid_offset = tl.program_id(1)

    case_num = tl.load(META_INFO+tl.arange(0,1)+0)
    case_num = tl.sum(case_num)
    _base_case_offsets = tl.full((1,) , 1,tl.int32)

    count=0
    num_blocks = tl.sum(tl.full((1,) , 0,tl.int32))
    flag=0
    cur_case = -1  # cur_case : 현재 어떤 case에 속하는지
    cur_base_offsets=-1  # cur_base_offsets : 현재 caes의 base_ptr이 몇개인지 나타내는 base_case를 가리키는 pointer
    cur_case_blocks=-1 # cur_case_blocks : 현재 case에 context당 몇개에 thread block이 할당되는지
    prev_case_num_blocks=-1 # prev_case_num_blocks : 현재 case의 이전 case에 몇개의 thread block이 총 할당되었는지
    cur_base_case= -1 # cur_base_case : 현재 caes의 base_ptr이 몇개인지
    for i in range(case_num) :
        _base_case = tl.load(META_INFO+tl.arange(0,1)+_base_case_offsets)
        loop_count = tl.sum(_base_case)
        _cur_blocks = tl.load(META_INFO+tl.arange(0,1)+_base_case_offsets+1)
        temp_cur_blocks = tl.sum(_cur_blocks)
        if pid_offset < num_blocks + temp_cur_blocks and flag==0 :
            
            cur_case=i
            flag=1
            cur_base_offsets = tl.sum(_base_case_offsets)
            cur_case_blocks=temp_cur_blocks
            prev_case_num_blocks = num_blocks
            cur_base_case = tl.sum(_base_case)
        _base_case_offsets += _base_case * info_len + 2 
        num_blocks +=temp_cur_blocks

    cur_context_length  = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+4))
    cur_pid_offsets = pid_offset - prev_case_num_blocks
    # cur_pid_offsets : 현재 batch의 pid offset에서 이전의 case들을 계산하는 thread block의 개수들을 뺀다.
    cur_case_blocks = cur_case_blocks // cur_context_length # cur_case_block에 case 전체에 할당하는 block수를 저장하였는데, 
    # context당 block수로 변경하기위해서 context로 나눠준다.
    cur_ctx_blocks=0 # cur_ctx_blocks : 현재 case에서 pid를 통해 몇번 째 context에 속하는 지 계산하기 위한 변수이다.
    ctx=-1
    for c in range(cur_context_length) :
        if cur_ctx_blocks <= cur_pid_offsets and cur_pid_offsets <cur_ctx_blocks + cur_case_blocks :
            ctx=c
        cur_ctx_blocks +=cur_case_blocks

    cur_blocks_offset_in_ctx = cur_pid_offsets % cur_case_blocks
   
    _base_h_offset = base_ptr //W 
    _base_w_offset = base_ptr % W

    # if pid_b_h == 0 and pid_offset == 0:
    #     tl.device_print("_base_h_offset" ,  _base_h_offset)
    #     tl.device_print("_base_w_offset" ,  _base_w_offset)

    for b in range(cur_base_case):
        
        #cur_base_region_H  : 현재 base_ptr의 총계산하는 범위의 H
        #cur_base_region
        # _W  : 현재 base_ptr의 총계산하는 범위의 W
        #   위 둘을 곱하면 per_block_영역 * context 수
        #cur_base_H,cur_base_W : 현재 case 의 현재 base의 window의 Height,Width를 나타냄.
        #cur_base_ptr : 현재 base case의 시작 ptr 
        # cur_base_W_offset, cur_base_H_offset : 현재 case, 현재 base에서 여러 context가 있을때 H방향으로 얼만큼,W방향으로 얼만큼인지.
        #                                   : cur_base_H  * H방향에서 몇번째인지 , cur_base_W * W방향에서 몇번째인지.
        cur_base_region_H = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+6))
        cur_base_region_W = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+7))
        cur_base_H = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+2))
        cur_base_W = tl.sum(tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+3))
        cur_base_ptr = tl.load(META_INFO+tl.arange(0,1)+cur_base_offsets+1+info_len*b+1)
        cur_base_W_offset = (ctx%(cur_base_region_W//cur_base_W)) * cur_base_W
        cur_base_H_offset  = (ctx //(cur_base_region_W//cur_base_W)) * cur_base_H


        m_i = tl.zeros([BLOCK_SIZE],dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_SIZE],dtype=tl.float32)
        acc = tl.zeros([BLOCK_SIZE,DIM] , dtype=tl.float32)
        qk_scale = sm_scale * 1.44269504 # 1.44269504 : 1 / log_2(e)  , 계산효율을 위해서 2인 log로 진행.

        offs_mo = tl.arange(0,BLOCK_SIZE) + ((cur_blocks_offset_in_ctx*BLOCK_SIZE)//cur_base_W) * W + (cur_blocks_offset_in_ctx*BLOCK_SIZE)%cur_base_W
        offs_ni = tl.arange(0,DIM)
        offs_no = tl.arange(0,DIM) + DIM*head_offset
        start=(cur_blocks_offset_in_ctx*BLOCK_SIZE)//cur_base_W 
        end = ((cur_blocks_offset_in_ctx+1) * BLOCK_SIZE)//cur_base_W 

        
        for i in range(start+1,end+2) : 
            offs_mo = tl.where(offs_mo<W*(i-1)+cur_base_W,offs_mo,offs_mo+W-cur_base_W)

        # relative_position_bias
        
        rpb_offs_mq = ((((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mo)//W - _base_h_offset) %H + H) %WINDOW_H) * WINDOW_W + (((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mo)%W - _base_w_offset) % W + W )  %WINDOW_W
        
        mo_boundary = min(end*W+((cur_blocks_offset_in_ctx+1) * BLOCK_SIZE) % cur_base_W , (cur_base_H-1)*W + cur_base_W)
        
        mask_o = (offs_mo[:,None] < mo_boundary )& (offs_no[None,:] >=0)
        
        # if mo_boundary == (cur_base_H-1)*W + cur_base_W:
        attn_mask_q = offs_mo < mo_boundary
        
        offs_mo = offs_mo % ((cur_base_H-1)*W + cur_base_W)
        query_ptrs = query_ptr + batch_offset * (H * W * NUM_HEADS) * DIM + head_offset * (H * W) * DIM +  (cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset) * DIM + offs_mo[:,None] * DIM + offs_ni[None,:]
        
 
        q=tl.load(query_ptrs,mask=mask_o,other=0.)
        
        if DTYPE == tl.float16 :
            q=(q * qk_scale).to(tl.float16)
        else :
            q=(q * qk_scale)
        
        for c in range(cur_case_blocks):
            offs_mi = tl.arange(0,BLOCK_SIZE)+ ((c*BLOCK_SIZE)//cur_base_W) * W + (c*BLOCK_SIZE)%cur_base_W
            # offs_mi : input을 block load하기 위해 사용하는 block pointer
            #           : 시작점은 계산하는 window 내에서 현재 block이 시작하는 위치
            #           : 전체 H,W 의 shape에 대하여 현재 blcok이 시작하는 window내 row와 col을 통해 
            #           :  W * row + col 로 offset을 계산한게 된다.
            start=(c*BLOCK_SIZE)//cur_base_W # start :  window내에서 현재 block이 시작하는 position의 row방향 offset
            end = ((c+1) * BLOCK_SIZE)//cur_base_W # end:  window내에서 현재 block이 끝나나는 position의 row방향 offset
            for i in range(start+1,end+2) : 
                offs_mi = tl.where(offs_mi<W*(i-1)+cur_base_W,offs_mi,offs_mi+W-cur_base_W)
            mask_boundary = min(end*W+((c+1)*BLOCK_SIZE) % cur_base_W , (cur_base_H-1)*W + cur_base_W)
            # mask_boudnary :전체 (H,W)를 기준으로  window의 마지막 position offset
            #               : W* row + col 이런식으로 구한다.
            mask_i = (offs_mi[:,None] < mask_boundary) & (offs_ni[None,:]>=0)
            
            attn_mask_k = offs_mi < mask_boundary
            # offs_mi = offs_mi % (mask_boundary)
            # realtive_position ky
            rpb_offs_mk = ((((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mi)//W - _base_h_offset) %H + H) %WINDOW_H) * WINDOW_W + (((cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset+offs_mi)%W - _base_w_offset) % W + W )  %WINDOW_W

            offs_mi = offs_mi % ((cur_base_H-1)*W + cur_base_W)
     
            value_ptrs = value_ptr+ batch_offset * H * W * NUM_HEADS * DIM + head_offset * H * W * DIM + (cur_base_ptr+cur_base_H_offset*W+cur_base_W_offset) * DIM +offs_mi[:,None] * DIM  + offs_ni[None,:]
            key_ptrs = key_ptr+ batch_offset * H * W * NUM_HEADS * DIM + head_offset * H * W * DIM + (cur_base_ptr+cur_base_H_offset*W+cur_base_W_offset) * DIM +offs_mi[:,None] * DIM  + offs_ni[None,:]

            k= tl.load(key_ptrs,mask= mask_i, other=0.)
            v= tl.load(value_ptrs,mask= mask_i, other=0.)



            # --- compute --------

            k=k.trans()
            
            qk = tl.dot(q,k)
            
            rpb = tl.load(rpb_bias_ptr + head_offset * (WINDOW_H*WINDOW_W)**2 + rpb_offs_mq[:,None] *(WINDOW_H*WINDOW_W) + rpb_offs_mk[None,:] )
            rpb = rpb * 1.44269504 # scale 1/ln2  
            qk = qk + rpb  
            if mo_boundary == (cur_base_H-1)*W + cur_base_W or c== cur_case_blocks-1 :
                qk = qk + tl.where(attn_mask_q[:,None] & attn_mask_k[None,:] , 0 ,-1.0e6)

            m_i_new = tl.maximum(m_i,tl.max(qk,1))
            
            alpha = tl.math.exp2(m_i - m_i_new)

            p = tl.math.exp2(qk - m_i_new[:,None])

            if IS_DROPOUT :
                dropout_mask = tl.randn(current_seed,rpb_offs_mq[:,None] *(WINDOW_H*WINDOW_W) + rpb_offs_mk[None,:])
                p_keep = dropout_mask > prob
                p= tl.where(p_keep,p/(1-prob) ,0.0)
            
            if DTYPE == tl.float16 :
                p=p.to(tl.float16)
            # tl.device_print("dropout_mask"  ,dropout_mask.type)
            acc = acc*  alpha[:,None]

            acc = tl.dot(p,v,acc)
            # --- update m_i and l_i

            l_i = l_i * alpha + tl.sum(p,1)
            m_i = m_i_new 

        acc = acc/ l_i[:,None]
        L_ptrs = L_ptr +batch_offset * NUM_HEADS * (H*W) + head_offset * (H*W) + (cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset) + offs_mo
        # L_ptrs = L_ptr + batch_offset * head_offset * (H*W) + tl.arange(0,BLOCK_SIZE)                 
        


        tl.store(L_ptrs,m_i + tl.log2(l_i) ,  mask = attn_mask_q)
        O_ptrs = outputs_ptr + batch_offset * (H * W )* NUM_HEADS * DIM + (cur_base_ptr  +cur_base_H_offset*W+cur_base_W_offset) * (NUM_HEADS*DIM) + offs_mo[:,None] * (NUM_HEADS*DIM) + offs_no[None,:]

        acc = acc.to(tl.float16)

        tl.store(O_ptrs,acc,mask= mask_o)
        
        
    pass



class FusedQKVPlugin(trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):

    def __init__(self,fc=None,phase=None):
        trt.IPluginV3.__init__(self)
        trt.IPluginV3OneCore.__init__(self)
        trt.IPluginV3OneBuild.__init__(self)
        trt.IPluginV3OneRuntime.__init__(self)

        self.BLOCK_SIZE_K = -1
        self.BLOCK_SIZE_M= -1
        self.BLOCK_SIZE_N= -1
        self.NUM_WARP = -1
        self.WINDOW_W = 0
        self.WINDOW_H = 0
        self.B = -1
        self.C= -1
        self.DOT_STAGE=-1
        self.H=-1
        self.W=-1
        self.LOOP_STAGE=-1
        self.NUM_HEADS = -1


        self.num_outputs = 1
        self.plugin_namespace = "fused_window"
        self.plugin_name = "qkv" + self.plugin_namespace
        self.plugin_version = "1"

        if fc is not None:
            for f in fc:
                if f.name == "BLOCK_SIZE_K":
                    self.BLOCK_SIZE_K = f.data
                elif f.name == "BLOCK_SIZE_M":
                    self.BLOCK_SIZE_M = f.data
                elif f.name == "BLOCK_SIZE_N":
                    self.BLOCK_SIZE_N = f.data
                elif f.name == "NUM_WARP":
                    self.NUM_WARP = f.data
                elif f.name == "WINDOW_W":
                    self.WINDOW_W = f.data
                elif f.name == "WINDOW_H":
                    self.WINDOW_H = f.data
                elif f.name == "B":
                    self.B = f.data
                elif f.name == "C":
                    self.C = f.data
                elif f.name == "DOT_STAGE":
                    self.DOT_STAGE = f.data
                elif f.name == "H":
                    self.H = f.data
                elif f.name == "W":
                    self.W = f.data
                elif f.name == "LOOP_STAGE":
                    self.LOOP_STAGE = f.data
                elif f.name == "NUM_HEADS":
                    self.NUM_HEADS = f.data

        # pass
        if phase is not None :
            self.phase= phase


    def get_capability_interface(self, type):
        return self
    
    def get_output_data_types(self, input_types):
        return [input_types[0]]
    
    def get_output_shapes(self, inputs, shape_inputs, exprBuilder):
        qkv_dims = trt.DimsExprs(6)
        

        qkv_dims[0] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            exprBuilder.constant(3),
                                               exprBuilder.constant(0)   )

        
        qkv_dims[1] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[0][0],
                                               exprBuilder.constant(0)   )
        qkv_dims[2] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            exprBuilder.constant(int(self.NUM_HEADS[0])),
                                               exprBuilder.constant(0)   )
        qkv_dims[3] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[0][1],
                                               exprBuilder.constant(0)   )

        qkv_dims[4] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                    inputs[0][2],
                                        exprBuilder.constant(0)   )

        qkv_dims[5] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            exprBuilder.constant(int(self.C[0])//int(self.NUM_HEADS[0])),
                                               exprBuilder.constant(0)   )

        
        return [qkv_dims]
    
    def get_fields_to_serialize(self):
        """
        Gather all plugin parameters into a PluginFieldCollection for serialization.
        """
        fields = [
            trt.PluginField("BLOCK_SIZE_K", self.BLOCK_SIZE_K, trt.PluginFieldType.INT32),
            trt.PluginField("BLOCK_SIZE_M", self.BLOCK_SIZE_M, trt.PluginFieldType.INT32),
            trt.PluginField("BLOCK_SIZE_N", self.BLOCK_SIZE_N, trt.PluginFieldType.INT32),
            trt.PluginField("NUM_WARP", self.NUM_WARP, trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_W", self.WINDOW_W, trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_H", self.WINDOW_H, trt.PluginFieldType.INT32),
            trt.PluginField("B", self.B, trt.PluginFieldType.INT32),
            trt.PluginField("C", self.C, trt.PluginFieldType.INT32),
            trt.PluginField("DOT_STAGE", self.DOT_STAGE, trt.PluginFieldType.INT32),
            trt.PluginField("H", self.H, trt.PluginFieldType.INT32),
            trt.PluginField("W", self.W, trt.PluginFieldType.INT32),
            trt.PluginField("LOOP_STAGE", self.LOOP_STAGE, trt.PluginFieldType.INT32),
            trt.PluginField("NUM_HEADS", self.NUM_HEADS, trt.PluginFieldType.INT32),
        ]
        return trt.PluginFieldCollection(fields)
        

    def configure_plugin(self, inp, out):
        pass

    def on_shape_change(self, inp, out):
        pass
    def supports_format_combination(self, pos, in_out, num_inputs) :
        
        
        assert num_inputs == 3
        assert pos < len(in_out)
        # pass

        return True
    

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        x_dtype = trt.nptype(input_desc[0].type)
        weights_dtype  =trt.nptype(input_desc[1].type)
        bias_dtype  =trt.nptype(input_desc[2].type)
        
        qkv_dtype = trt.nptype(output_desc[0].type)
        

        x_mem = cp.cuda.UnownedMemory(
            inputs[0], volume(input_desc[0].dims) * cp.dtype(x_dtype).itemsize, self
        )
        weights_mem = cp.cuda.UnownedMemory(
            inputs[1], volume(input_desc[1].dims) * cp.dtype(weights_dtype).itemsize, self
        )
        bias_mem = cp.cuda.UnownedMemory(
            inputs[2], volume(input_desc[2].dims) * cp.dtype(bias_dtype).itemsize, self
        )

        qkv_mem = cp.cuda.UnownedMemory(
            outputs[0],
            volume(output_desc[0].dims) * cp.dtype(qkv_dtype).itemsize,
            self,
        )



        
        x_ptr = cp.cuda.MemoryPointer(x_mem,0)
        weights_ptr = cp.cuda.MemoryPointer(weights_mem,0)
        bias_ptr = cp.cuda.MemoryPointer(bias_mem,0)
        
        qkv_ptr = cp.cuda.MemoryPointer(qkv_mem,0)

        qkv_d = cp.ndarray(tuple(output_desc[0].dims) ,dtype =qkv_dtype , memptr = qkv_ptr)
        
        x_d = cp.ndarray(tuple(input_desc[0].dims) ,dtype = x_dtype , memptr = x_ptr)
        weights_d = cp.ndarray( tuple(input_desc[1].dims),dtype  = weights_dtype, memptr = weights_ptr)
        bias_d = cp.ndarray( tuple(input_desc[2].dims),dtype = bias_dtype, memptr = bias_ptr)
        
        
        ext_stream = torch.cuda.ExternalStream(
            stream,  # raw pointer
            device ="cuda"
        )
        org_stream = torch.cuda.current_stream(device="cuda")

        torch.cuda.set_stream(ext_stream)

        qkv_t = torch.as_tensor( qkv_d ,device='cuda')
        x_t = torch.as_tensor( x_d ,device='cuda')
        weights_t = torch.as_tensor( weights_d ,device='cuda')
        bias_t = torch.as_tensor( bias_d ,device='cuda')
        TRITON_DTYPE = None
        if qkv_t.dtype == torch.float16 :
            TRITON_DTYPE = tl.float16
        elif qkv_t.dtype == torch.float32 :
            TRITON_DTYPE = tl.float32
        NUM_HEADS = int(self.NUM_HEADS[0])
        H = int(self.H[0])
        W = int(self.W[0])
        DIM = int(self.C[0])//int(self.NUM_HEADS[0])

        C = int(self.C[0])
        BLOCK_SIZE_M = int(self.BLOCK_SIZE_M[0])
        BLOCK_SIZE_N = int(self.BLOCK_SIZE_N[0])
        BLOCK_SIZE_K = int(self.BLOCK_SIZE_K[0])

        WINDOW_H = int(self.WINDOW_H[0])
        WINDOW_W = int(self.WINDOW_W[0])
        NUM_WARP = int(self.NUM_WARP[0])
        DOT_STAGE = int(self.DOT_STAGE[0])
        LOOP_STAGE = int(self.LOOP_STAGE[0])
        B = input_desc[0].dims[0]
        qkv_grid = lambda META :((B*H*W*NUM_HEADS//BLOCK_SIZE_M) // triton.cdiv(BLOCK_SIZE_N,C//NUM_HEADS),)
        fused_qkv_kernel[qkv_grid](x_t,weights_t,qkv_t,bias_t,B=B ,H=H, W=W, dim=C//NUM_HEADS,num_head=NUM_HEADS,
                        stride_am=x_t.stride(0),stride_bn=weights_t.stride(0),BLOCK_PER_WINDOW=triton.cdiv(H*W,BLOCK_SIZE_M),
                        NUM_HEAD_CAL=(BLOCK_SIZE_N)//(C//NUM_HEADS) , BLOCK_SIZE_M=BLOCK_SIZE_M,BLOCK_SIZE_N=BLOCK_SIZE_N,BLOCK_SIZE_K = BLOCK_SIZE_K,masks=0,
                        BATCH_LCM=math.lcm(H*W,BLOCK_SIZE_M)//(H*W),LOOP_COUNT =triton.cdiv((C//NUM_HEADS)*NUM_HEADS,BLOCK_SIZE_K) ,LOOP_STAGE = LOOP_STAGE,
                        AB_DTYPE= TRITON_DTYPE,
                        num_warps=NUM_WARP,num_stages=DOT_STAGE)

        torch.cuda.set_stream(org_stream)


    def attach_to_context(self,context) :
        return self.clone()
    
    def clone(self) :
        cloned_plugin = FusedQKVPlugin()
        cloned_plugin.__dict__.update(self.__dict__)

        return cloned_plugin
    

    def set_tactic(self, tactic):
        self.tactic = tactic
    # def get_valid_tactics(self):
    #     pass
    
class FusedQKVPluginCreator(trt.IPluginCreatorV3One):

    def __init__(self):
        trt.IPluginCreatorV3One.__init__(self)
        self.plugin_namespace="fused_window"
        self.name = "qkv" + self.plugin_namespace
        self.plugin_version = "1"
        self.field_names = trt.PluginFieldCollection([
            trt.PluginField("BLOCK_SIZE_K", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("BLOCK_SIZE_M", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("BLOCK_SIZE_N", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("NUM_WARP", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_W", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_H", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("B", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("C", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("DOT_STAGE", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("H", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("W", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("LOOP_STAGE", np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("NUM_HEADS", np.array([]), trt.PluginFieldType.INT32),
        ])
        pass



    def create_plugin(self,name,fc,phase):
        return FusedQKVPlugin(fc, phase)
        pass 


class FusedWindowPlugin(trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):

    def __init__(self,fc=None,phase=None):
        trt.IPluginV3.__init__(self)
        trt.IPluginV3OneCore.__init__(self)
        trt.IPluginV3OneBuild.__init__(self)
        trt.IPluginV3OneRuntime.__init__(self)

        self.BLOCK_SIZE = 16
        self.CASE_INFO_NUM = -1
        self.IS_DROPOUT = 0
        self.PER_BATCH_BLOCKS=-1
        self.base_ptr = -1
        self.current_seed =0
        self.prob =0.0
        self.sm_scale = 0.0
        self.WINDOW_W = 0
        self.WINDOW_H = 0


        self.num_outputs = 2
        self.plugin_namespace = "fused_window"
        self.plugin_name = "attn" + self.plugin_namespace
        self.plugin_version = "1"

        if fc is not None :

            for f in  fc :
                if f.name == "BLOCK_SIZE" :
                    self.BLOCK_SIZE = f.data
                elif f.name == "CASE_INFO_NUM" :
                    self.CASE_INFO_NUM = f.data
                elif f.name == "PER_BATCH_BLOCKS" :
                    self.PER_BATCH_BLOCKS  = f.data
                elif f.name == "IS_DROPOUT" :
                    self.IS_DROPOUT = f.data
                elif f.name == "base_ptr" :
                    self.base_ptr = f.data
                elif f.name == "prob" :
                    self.prob = f.data
                elif f.name == "sm_scale":
                    self.sm_scale = f.data
                elif f.name == "WINDOW_H":
                    self.WINDOW_H = f.data
                elif f.name == "WINDOW_W":
                    self.WINDOW_W = f.data
                elif f.name == "current_seed":
                    self.current_seed = f.data

        # pass
        if phase is not None :
            self.phase= phase


    def get_capability_interface(self, type):
        return self
    


    def get_output_data_types(self, input_types):
        return [input_types[1] , input_types[1]]
    
    def get_output_shapes(self, inputs, shape_inputs, exprBuilder):
        output_dims = trt.DimsExprs(4)
        L_dims = trt.DimsExprs(2)
        
        output_dims[0] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[1][0],
                                               exprBuilder.constant(0)   )
        output_dims[1] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[1][2],
                                               exprBuilder.constant(0)   )
        output_dims[2] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[1][3],
                                               exprBuilder.constant(0)   )
        output_dims[3] = exprBuilder.operation(trt.DimensionOperation.PROD,
                                            inputs[1][1],
                                               inputs[1][4]   )
        
        L_dims[0] = exprBuilder.operation(trt.DimensionOperation.PROD ,
                                          inputs[1][0],
                                          inputs[1][1])
        
        L_dims[1] = exprBuilder.operation(trt.DimensionOperation.PROD ,
                                          inputs[1][2],
                                          inputs[1][3])
        return [output_dims,L_dims]
    
    def get_fields_to_serialize(self):
        return trt.PluginFieldCollection([
            trt.PluginField("BLOCK_SIZE", self.BLOCK_SIZE, trt.PluginFieldType.INT32),
                trt.PluginField("CASE_INFO_NUM" , self.CASE_INFO_NUM, trt.PluginFieldType.INT32),
            trt.PluginField("IS_DROPOUT" ,self.IS_DROPOUT , trt.PluginFieldType.INT32),
            trt.PluginField("PER_BATCH_BLOCKS" , self.PER_BATCH_BLOCKS ,trt.PluginFieldType.INT32),
            trt.PluginField("base_ptr" , self.base_ptr ,trt.PluginFieldType.INT32),
            trt.PluginField("current_seed" , self.current_seed ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_H" , self.WINDOW_H ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_W" , self.WINDOW_W ,trt.PluginFieldType.INT32),
            trt.PluginField("prob" , self.prob ,trt.PluginFieldType.FLOAT32),
            trt.PluginField("sm_scale" , self.sm_scale ,trt.PluginFieldType.FLOAT32)
        ])
    

    def configure_plugin(self, inp, out):
        pass

    def on_shape_change(self, inp, out):
        pass
    def supports_format_combination(self, pos, in_out, num_inputs) :
        assert num_inputs == 5
        assert pos < len(in_out)
        # pass
        return True
    

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        meta_dtype = trt.nptype(input_desc[0].type)
        q_dtype  =trt.nptype(input_desc[1].type)
        k_dtype  =trt.nptype(input_desc[2].type)
        v_dtype  =trt.nptype(input_desc[3].type)
        rpb_dtype  =trt.nptype(input_desc[4].type)

        output_dtype = trt.nptype(output_desc[0].type)
        L_dtype = trt.nptype(output_desc[1].type)

        meta_mem = cp.cuda.UnownedMemory(
            inputs[0], volume(input_desc[0].dims) * cp.dtype(meta_dtype).itemsize, self
        )
        q_mem = cp.cuda.UnownedMemory(
            inputs[1], volume(input_desc[1].dims) * cp.dtype(q_dtype).itemsize, self
        )
        k_mem = cp.cuda.UnownedMemory(
            inputs[2], volume(input_desc[2].dims) * cp.dtype(k_dtype).itemsize, self
        )
        v_mem = cp.cuda.UnownedMemory(
            inputs[3], volume(input_desc[3].dims) * cp.dtype(v_dtype).itemsize, self
        )

        rpb_mem = cp.cuda.UnownedMemory(
            inputs[4], volume(input_desc[4].dims) * cp.dtype(rpb_dtype).itemsize, self
        )
        output_mem = cp.cuda.UnownedMemory(
            outputs[0],
            volume(output_desc[0].dims) * cp.dtype(output_dtype).itemsize,
            self,
        )
        L_mem = cp.cuda.UnownedMemory(
            outputs[1],
            volume(output_desc[1].dims) * cp.dtype(L_dtype).itemsize,
            self,
        )

        
        meta_ptr = cp.cuda.MemoryPointer(meta_mem,0)
        q_ptr = cp.cuda.MemoryPointer(q_mem,0)
        k_ptr = cp.cuda.MemoryPointer(k_mem,0)
        v_ptr = cp.cuda.MemoryPointer(v_mem,0)
        rpb_ptr = cp.cuda.MemoryPointer(rpb_mem,0)
        output_ptr = cp.cuda.MemoryPointer(output_mem,0)
        L_ptr = cp.cuda.MemoryPointer(L_mem,0) 

        output_d = cp.ndarray(tuple(output_desc[0].dims) ,dtype =output_dtype , memptr = output_ptr)
        L_d = cp.ndarray(tuple(output_desc[1].dims) ,dtype = L_dtype , memptr = L_ptr)
        meta_d = cp.ndarray(tuple(input_desc[0].dims) ,dtype = meta_dtype , memptr = meta_ptr)
        q_d = cp.ndarray( tuple(input_desc[1].dims),dtype  = q_dtype, memptr = q_ptr)
        k_d = cp.ndarray( tuple(input_desc[2].dims),dtype = k_dtype, memptr = k_ptr)
        v_d = cp.ndarray( tuple(input_desc[3].dims),dtype = v_dtype, memptr = v_ptr)
        rpb_d = cp.ndarray(tuple(input_desc[4].dims) ,dtype = rpb_dtype, memptr = rpb_ptr)
        
        ext_stream = torch.cuda.ExternalStream(
            stream,  # raw pointer
            device ="cuda"
        )
        org_stream = torch.cuda.current_stream(device="cuda")

        torch.cuda.set_stream(ext_stream)

        output_t = torch.as_tensor( output_d ,device='cuda')
        L_t = torch.as_tensor( L_d ,device='cuda')
        meta_t = torch.as_tensor( meta_d ,device='cuda')
        q_t = torch.as_tensor( q_d ,device='cuda')
        k_t = torch.as_tensor( k_d ,device='cuda')
        v_t = torch.as_tensor(  v_d,device='cuda')
        rpb_t = torch.as_tensor( rpb_d ,device='cuda')
        TRITON_DTYPE = None
        if q_t.dtype == torch.float32 :
            TRITON_DTYPE= tl.float32
        elif q_t.dtype == torch.float16 :
            TRITON_DTYPE = tl.float16
        NUM_HEADS = input_desc[1].dims[1]
        H = input_desc[1].dims[2]
        W = input_desc[1].dims[3]
        DIM = input_desc[1].dims[4]
        sm_scale = float(self.sm_scale[0])
        base_ptr = int(self.base_ptr[0])
        current_seed = int(self.current_seed[0])
        prob = float(self.prob[0])
        PER_BATCH_BLOCKS = int(self.PER_BATCH_BLOCKS[0])
        CASE_INFO_NUM = int(self.CASE_INFO_NUM[0])
        BLOCK_SIZE = int(self.BLOCK_SIZE[0])
        WINDOW_H = int(self.WINDOW_H[0])
        WINDOW_W = int(self.WINDOW_W[0])
        IS_DROPOUT = int(self.IS_DROPOUT[0])
        B = input_desc[1].dims[0]
        grid =  lambda META : (B* NUM_HEADS,PER_BATCH_BLOCKS,)
        fused_window_attention[grid](
            meta_t, q_t, k_t, v_t, output_t, L_t,
            sm_scale, base_ptr, rpb_t,
            current_seed, prob,
            PER_BATCH_BLOCKS=PER_BATCH_BLOCKS,
            CASE_INFO_NUM=CASE_INFO_NUM,
            H=H, W=W,
            BLOCK_SIZE=BLOCK_SIZE,
            DIM=DIM,
            NUM_HEADS=NUM_HEADS,
            WINDOW_W=WINDOW_W,
            WINDOW_H=WINDOW_H,
            IS_DROPOUT=IS_DROPOUT,
            DTYPE=TRITON_DTYPE,
            num_warps=1,           # 추가 옵션도 그대로 전달
            )
        torch.cuda.set_stream(org_stream)

    def attach_to_context(self,context) :
        return self.clone()
    
    def clone(self) :
        cloned_plugin = FusedWindowPlugin()
        cloned_plugin.__dict__.update(self.__dict__)

        return cloned_plugin
    

    def set_tactic(self, tactic):
        self.tactic = tactic
    # def get_valid_tactics(self):
    #     pass
    
class FusedWindowPluginCreator(trt.IPluginCreatorV3One):

    def __init__(self):
        trt.IPluginCreatorV3One.__init__(self)
        self.plugin_namespace="fused_window"
        self.name = "attn" + self.plugin_namespace
        self.plugin_version = "1"
        self.field_names = trt.PluginFieldCollection([
            trt.PluginField("BLOCK_SIZE" , np.array([]), trt.PluginFieldType.INT32) ,
            trt.PluginField("CASE_INFO_NUM" , np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("IS_DROPOUT" , np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("PER_BATCH_BLOCKS" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("base_ptr" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("current_seed" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_H" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_W" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("prob" , np.array([]) ,trt.PluginFieldType.FLOAT32),
            trt.PluginField("sm_scale" , np.array([]) ,trt.PluginFieldType.FLOAT32)
        ])
        pass



    def create_plugin(self,name,fc,phase):
        return FusedWindowPlugin(fc, phase)
        pass 



class FusedWindowV2Plugin(trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):

    def __init__(self,fc=None,phase=None):
        trt.IPluginV3.__init__(self)
        trt.IPluginV3OneCore.__init__(self)
        trt.IPluginV3OneBuild.__init__(self)
        trt.IPluginV3OneRuntime.__init__(self)

        self.BLOCK_SIZE = 16
        self.CASE_INFO_NUM = -1
        self.IS_DROPOUT = 0
        self.PER_BATCH_BLOCKS=-1
        self.base_ptr = -1
        self.current_seed =0
        self.prob =0.0
        # self.sm_scale = 0.0
        self.WINDOW_W = 0
        self.WINDOW_H = 0


        self.num_outputs = 2
        self.plugin_namespace = "fused_window"
        self.plugin_name = "attn_v2" + self.plugin_namespace
        self.plugin_version = "1"

        if fc is not None :

            for f in  fc :
                if f.name == "BLOCK_SIZE" :
                    self.BLOCK_SIZE = f.data
                elif f.name == "CASE_INFO_NUM" :
                    self.CASE_INFO_NUM = f.data
                elif f.name == "PER_BATCH_BLOCKS" :
                    self.PER_BATCH_BLOCKS  = f.data
                elif f.name == "IS_DROPOUT" :
                    self.IS_DROPOUT = f.data
                elif f.name == "base_ptr" :
                    self.base_ptr = f.data
                elif f.name == "prob" :
                    self.prob = f.data
                # elif f.name == "sm_scale":
                #     self.sm_scale = f.data
                elif f.name == "WINDOW_H":
                    self.WINDOW_H = f.data
                elif f.name == "WINDOW_W":
                    self.WINDOW_W = f.data
                elif f.name == "current_seed":
                    self.current_seed = f.data

        # pass
        if phase is not None :
            self.phase= phase


    def get_capability_interface(self, type):
        return self
    


    def get_output_data_types(self, input_types):
        return [input_types[1] , input_types[1]]
    
    def get_output_shapes(self, inputs, shape_inputs, exprBuilder):
        output_dims = trt.DimsExprs(4)
        L_dims = trt.DimsExprs(2)
        
        output_dims[0] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[1][0],
                                               exprBuilder.constant(0)   )
        output_dims[1] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[1][2],
                                               exprBuilder.constant(0)   )
        output_dims[2] = exprBuilder.operation(trt.DimensionOperation.SUM,
                                            inputs[1][3],
                                               exprBuilder.constant(0)   )
        output_dims[3] = exprBuilder.operation(trt.DimensionOperation.PROD,
                                            inputs[1][1],
                                               inputs[1][4]   )
        
        L_dims[0] = exprBuilder.operation(trt.DimensionOperation.PROD ,
                                          inputs[1][0],
                                          inputs[1][1])
        
        L_dims[1] = exprBuilder.operation(trt.DimensionOperation.PROD ,
                                          inputs[1][2],
                                          inputs[1][3])
        return [output_dims,L_dims]
    
    def get_fields_to_serialize(self):
        return trt.PluginFieldCollection([
            trt.PluginField("BLOCK_SIZE", self.BLOCK_SIZE, trt.PluginFieldType.INT32),
                trt.PluginField("CASE_INFO_NUM" , self.CASE_INFO_NUM, trt.PluginFieldType.INT32),
            trt.PluginField("IS_DROPOUT" ,self.IS_DROPOUT , trt.PluginFieldType.INT32),
            trt.PluginField("PER_BATCH_BLOCKS" , self.PER_BATCH_BLOCKS ,trt.PluginFieldType.INT32),
            trt.PluginField("base_ptr" , self.base_ptr ,trt.PluginFieldType.INT32),
            trt.PluginField("current_seed" , self.current_seed ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_H" , self.WINDOW_H ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_W" , self.WINDOW_W ,trt.PluginFieldType.INT32),
            trt.PluginField("prob" , self.prob ,trt.PluginFieldType.FLOAT32),
            # trt.PluginField("sm_scale" , self.sm_scale ,trt.PluginFieldType.FLOAT32)
        ])
    

    def configure_plugin(self, inp, out):
        pass

    def on_shape_change(self, inp, out):
        pass
    def supports_format_combination(self, pos, in_out, num_inputs) :
        assert num_inputs == 6
        assert pos < len(in_out)
        # pass
        return True
    

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        meta_dtype = trt.nptype(input_desc[0].type)
        q_dtype  =trt.nptype(input_desc[1].type)
        k_dtype  =trt.nptype(input_desc[2].type)
        v_dtype  =trt.nptype(input_desc[3].type)
        rpb_dtype  =trt.nptype(input_desc[4].type)
        scale_dtype  =trt.nptype(input_desc[5].type)

        output_dtype = trt.nptype(output_desc[0].type)
        L_dtype = trt.nptype(output_desc[1].type)

        meta_mem = cp.cuda.UnownedMemory(
            inputs[0], volume(input_desc[0].dims) * cp.dtype(meta_dtype).itemsize, self
        )
        q_mem = cp.cuda.UnownedMemory(
            inputs[1], volume(input_desc[1].dims) * cp.dtype(q_dtype).itemsize, self
        )
        k_mem = cp.cuda.UnownedMemory(
            inputs[2], volume(input_desc[2].dims) * cp.dtype(k_dtype).itemsize, self
        )
        v_mem = cp.cuda.UnownedMemory(
            inputs[3], volume(input_desc[3].dims) * cp.dtype(v_dtype).itemsize, self
        )

        rpb_mem = cp.cuda.UnownedMemory(
            inputs[4], volume(input_desc[4].dims) * cp.dtype(rpb_dtype).itemsize, self
        )

        scale_mem = cp.cuda.UnownedMemory(
            inputs[5], volume(input_desc[5].dims) * cp.dtype(scale_dtype).itemsize, self
        )
        output_mem = cp.cuda.UnownedMemory(
            outputs[0],
            volume(output_desc[0].dims) * cp.dtype(output_dtype).itemsize,
            self,
        )
        L_mem = cp.cuda.UnownedMemory(
            outputs[1],
            volume(output_desc[1].dims) * cp.dtype(L_dtype).itemsize,
            self,
        )

        
        meta_ptr = cp.cuda.MemoryPointer(meta_mem,0)
        q_ptr = cp.cuda.MemoryPointer(q_mem,0)
        k_ptr = cp.cuda.MemoryPointer(k_mem,0)
        v_ptr = cp.cuda.MemoryPointer(v_mem,0)
        rpb_ptr = cp.cuda.MemoryPointer(rpb_mem,0)
        scale_ptr = cp.cuda.MemoryPointer(scale_mem,0)
        output_ptr = cp.cuda.MemoryPointer(output_mem,0)
        L_ptr = cp.cuda.MemoryPointer(L_mem,0) 

        output_d = cp.ndarray(tuple(output_desc[0].dims) ,dtype =output_dtype , memptr = output_ptr)
        L_d = cp.ndarray(tuple(output_desc[1].dims) ,dtype = L_dtype , memptr = L_ptr)
        meta_d = cp.ndarray(tuple(input_desc[0].dims) ,dtype = meta_dtype , memptr = meta_ptr)
        q_d = cp.ndarray( tuple(input_desc[1].dims),dtype  = q_dtype, memptr = q_ptr)
        k_d = cp.ndarray( tuple(input_desc[2].dims),dtype = k_dtype, memptr = k_ptr)
        v_d = cp.ndarray( tuple(input_desc[3].dims),dtype = v_dtype, memptr = v_ptr)
        rpb_d = cp.ndarray(tuple(input_desc[4].dims) ,dtype = rpb_dtype, memptr = rpb_ptr)
        scale_d = cp.ndarray(tuple(input_desc[5].dims) ,dtype = scale_dtype, memptr = scale_ptr)
        ext_stream = torch.cuda.ExternalStream(
            stream,  # raw pointer
            device ="cuda"
        )
        org_stream = torch.cuda.current_stream(device="cuda")

        torch.cuda.set_stream(ext_stream)

        output_t = torch.as_tensor( output_d ,device='cuda')
        L_t = torch.as_tensor( L_d ,device='cuda')
        meta_t = torch.as_tensor( meta_d ,device='cuda')
        q_t = torch.as_tensor( q_d ,device='cuda')
        k_t = torch.as_tensor( k_d ,device='cuda')
        v_t = torch.as_tensor(  v_d,device='cuda')
        rpb_t = torch.as_tensor( rpb_d ,device='cuda')
        scale_t = torch.as_tensor( scale_d ,device='cuda')
        TRITON_DTYPE = None
        if q_t.dtype == torch.float32 :
            TRITON_DTYPE= tl.float32
        elif q_t.dtype == torch.float16 :
            TRITON_DTYPE = tl.float16
        NUM_HEADS = input_desc[1].dims[1]
        H = input_desc[1].dims[2]
        W = input_desc[1].dims[3]
        DIM = input_desc[1].dims[4]
        # sm_scale = float(self.sm_scale[0])
        base_ptr = int(self.base_ptr[0])
        current_seed = int(self.current_seed[0])
        prob = float(self.prob[0])
        PER_BATCH_BLOCKS = int(self.PER_BATCH_BLOCKS[0])
        CASE_INFO_NUM = int(self.CASE_INFO_NUM[0])
        BLOCK_SIZE = int(self.BLOCK_SIZE[0])
        WINDOW_H = int(self.WINDOW_H[0])
        WINDOW_W = int(self.WINDOW_W[0])
        IS_DROPOUT = int(self.IS_DROPOUT[0])
        B = input_desc[1].dims[0]
        grid =  lambda META : (B* NUM_HEADS,PER_BATCH_BLOCKS,)
        fused_window_attention_v2[grid](
            meta_t, q_t, k_t, v_t, output_t, L_t,
            scale_t, base_ptr, rpb_t,
            current_seed, prob,
            PER_BATCH_BLOCKS=PER_BATCH_BLOCKS,
            CASE_INFO_NUM=CASE_INFO_NUM,
            H=H, W=W,
            BLOCK_SIZE=BLOCK_SIZE,
            DIM=DIM,
            NUM_HEADS=NUM_HEADS,
            WINDOW_W=WINDOW_W,
            WINDOW_H=WINDOW_H,
            IS_DROPOUT=IS_DROPOUT,
            DTYPE=TRITON_DTYPE,
            num_warps=1,           # 추가 옵션도 그대로 전달
            )
        torch.cuda.set_stream(org_stream)

    def attach_to_context(self,context) :
        return self.clone()
    
    def clone(self) :
        cloned_plugin = FusedWindowV2Plugin()
        cloned_plugin.__dict__.update(self.__dict__)

        return cloned_plugin
    

    def set_tactic(self, tactic):
        self.tactic = tactic
    # def get_valid_tactics(self):
    #     pass
    
class FusedWindowV2PluginCreator(trt.IPluginCreatorV3One):

    def __init__(self):
        trt.IPluginCreatorV3One.__init__(self)
        self.plugin_namespace="fused_window"
        self.name = "attn_v2" + self.plugin_namespace
        self.plugin_version = "1"
        self.field_names = trt.PluginFieldCollection([
            trt.PluginField("BLOCK_SIZE" , np.array([]), trt.PluginFieldType.INT32) ,
            trt.PluginField("CASE_INFO_NUM" , np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("IS_DROPOUT" , np.array([]), trt.PluginFieldType.INT32),
            trt.PluginField("PER_BATCH_BLOCKS" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("base_ptr" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("current_seed" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_H" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("WINDOW_W" , np.array([]) ,trt.PluginFieldType.INT32),
            trt.PluginField("prob" , np.array([]) ,trt.PluginFieldType.FLOAT32),
            # trt.PluginField("sm_scale" , np.array([]) ,trt.PluginFieldType.FLOAT32)
        ])
        pass



    def create_plugin(self,name,fc,phase):
        return FusedWindowV2Plugin(fc, phase)
        pass 