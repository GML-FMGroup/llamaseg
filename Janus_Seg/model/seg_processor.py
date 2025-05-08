from dataclasses import dataclass
from typing import Dict, List

import torch
from PIL.Image import Image

from transformers import LlamaTokenizerFast
from model.janus.models.image_processing_vlm import VLMImageProcessor
from model.janus.models.processing_vlm import DictOutput, VLChatProcessorOutput, VLChatProcessor, BatchedVLChatProcessorOutput


class SegProcessor(VLChatProcessor):
    def __init__(        
        self,
        image_processor: VLMImageProcessor,
        tokenizer: LlamaTokenizerFast,
        text_token_num: int = 80,
        **kwargs, 
    ):
        super().__init__(
            image_processor,
            tokenizer,
            **kwargs,
        )
        self.text_token_num = text_token_num
        self.input_ids_max_len_for_seg = self.num_image_tokens + self.text_token_num
        self.all_token_max_len = self.num_image_tokens * 2 + self.text_token_num - 1

        self.eos_idx = self.tokenizer.vocab.get('<｜end▁of▁sentence｜>')
        self.assistant_idx = self.tokenizer.vocab.get('<|Assistant|>')
        self.seg_start_tag = self.image_start_tag
    
    def process_one(
        self,
        prompt: str = None,
        conversations: List[Dict[str, str]] = None,
        images: List[Image] = None,
        return_dict: bool = True,
        **kwargs,
    ):
        """

        Args:
            prompt (str): the formatted prompt;
            conversations (List[Dict]): conversations with a list of messages;
            images (List[ImageType]): the list of images;
            **kwargs:

        Returns:
            outputs (BaseProcessorOutput): the output of the processor,
                - input_ids (torch.LongTensor): [N + image tokens]
                - target_ids (torch.LongTensor): [N + image tokens]
                - images (torch.FloatTensor): [n_images, 3, H, W]
                - image_id (int): the id of the image token
                - num_image_tokens (List[int]): the number of image tokens
        """

        assert (
            prompt is None or conversations is None
        ), "prompt and conversations cannot be used at the same time."

        if prompt is None:
            # apply sft format
            if 'add_image_start_tag' in kwargs and kwargs['add_image_start_tag'] == True:
                sft_format = self.apply_sft_template_for_multi_turn_prompts(
                    conversations=conversations,
                    sft_format=self.sft_format,
                    system_prompt='',
                )
                sft_format = sft_format + self.seg_start_tag
            else:
                sft_format = self.apply_sft_template_for_multi_turn_prompts(
                    conversations=conversations,
                    sft_format=self.sft_format,
                    system_prompt=self.system_prompt,
                )
            # print('-------------processing_vlm.py------------\nadd_image_start_tag:', kwargs['add_image_start_tag'], '\n---------------------')
            # print('sft_format', sft_format)
        else:
            sft_format = prompt

        # tokenize
        input_ids = self.tokenizer.encode(sft_format)
        input_ids = torch.LongTensor(input_ids)

        # add image tokens to the input_ids
        image_token_mask: torch.BoolTensor = input_ids == self.image_id
        image_indices = image_token_mask.nonzero()
        input_ids, num_image_tokens = self.add_image_token(
            image_indices=image_indices,
            input_ids=input_ids,
        )

        # load images
        images_outputs = self.image_processor(images, return_tensors="pt")

        prepare = VLChatProcessorOutput(
            sft_format=sft_format,
            input_ids=input_ids,
            pixel_values=images_outputs.pixel_values,
            num_image_tokens=num_image_tokens, 
        )

        # print(prepare)

        return prepare

    def __call__(
        self,
        *,
        prompt: str = None,
        conversations: List[Dict[str, str]] = None,
        images: List[Image] = None,
        force_batchify: bool = False,
        prepare_vqa_data: bool = False,
        padding_seg_inputs: bool = False,
        eval_left_pad: bool = False,
        inference_left_pad: bool = False,
        batch_eval_left_pad: bool = False,
        **kwargs,
    ):
        """

        Args:
            prompt (str): the formatted prompt;
            conversations (List[Dict]): conversations with a list of messages;
            images (List[ImageType]): the list of images;
            force_batchify (bool): force batchify the inputs;
            **kwargs:

        Returns:
            outputs (BaseProcessorOutput): the output of the processor,
                - input_ids (torch.LongTensor): [N + image tokens]
                - images (torch.FloatTensor): [n_images, 3, H, W]
                - image_id (int): the id of the image token
                - num_image_tokens (List[int]): the number of image tokens
        """

        prepare = self.process_one(
            prompt=prompt, conversations=conversations, images=images, 
            add_image_start_tag=kwargs['add_image_start_tag'] if 'add_image_start_tag' in kwargs else False,
        )

        if force_batchify:
            prepare = self.batchify([prepare])
        elif inference_left_pad:
            prepare = self.inference_left_pad(prepare)
        elif eval_left_pad:
            prepare = self.eval_left_pad(prepare)

        if prepare_vqa_data:
            prepare = self.prepare_vqa_data(prepare)
        elif padding_seg_inputs:
            prepare = self.padding_seg_inputs(prepare)

        return prepare

    def padding_seg_inputs(self, prepare):
        if prepare['input_ids'].shape[0] > self.input_ids_max_len_for_seg:
            prepare['input_ids'] = prepare['input_ids'][:self.input_ids_max_len_for_seg]
        input_ids_len = prepare['input_ids'].shape[0]
        
        input_ids = torch.full((self.input_ids_max_len_for_seg,), self.pad_id).long()
        attention_mask = torch.zeros((self.all_token_max_len,)).long()
        images_seq_mask = torch.zeros((self.input_ids_max_len_for_seg,)).bool()
        images_emb_mask = torch.ones((1, self.num_image_tokens)).bool()

        # left-padding
        delta_len = self.input_ids_max_len_for_seg - input_ids_len
        input_ids[delta_len:] = torch.LongTensor(prepare['input_ids'])
        images_seq_mask[delta_len:] = prepare['input_ids'] == self.image_id
        attention_mask[delta_len:] = 1

        pad_prepare = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=prepare['pixel_values'],
            images_seq_mask=images_seq_mask,
            images_emb_mask=images_emb_mask,
            sft_format=[prepare['sft_format']]
        )
        # print('input_ids', input_ids.shape, input_ids)
        # print('attention_mask', attention_mask.shape, attention_mask)
        # print('images_seq_mask', images_seq_mask.shape, images_seq_mask)
        # print('images_emb_mask', images_emb_mask.shape, images_emb_mask)
        # print(pad_prepare)
        # assert 1==2
        return pad_prepare

    def prepare_vqa_data(self, prepare):
        if prepare['input_ids'].shape[0] > self.all_token_max_len:
            prepare['input_ids'] = prepare['input_ids'][:self.all_token_max_len]
        input_ids_len = prepare['input_ids'].shape[0]

        input_ids = torch.full((self.all_token_max_len,), self.pad_id).long()
        attention_mask = torch.zeros((self.all_token_max_len,)).long()
        images_seq_mask = torch.zeros((self.all_token_max_len,)).bool()
        images_emb_mask = torch.ones((1, self.num_image_tokens)).bool()

        delta_len = self.all_token_max_len - input_ids_len
        input_ids[delta_len:] = torch.LongTensor(prepare['input_ids'])
        images_seq_mask[delta_len:] = prepare['input_ids'] == self.image_id
        attention_mask[delta_len:] = 1

        labels = input_ids.clone()
        # <｜end▁of▁sentence｜>
        eos_indices = torch.cat([torch.tensor([-1]), (input_ids == self.eos_idx).nonzero(as_tuple=True)[0][:-1]])
        # <|Assistant|>
        assistant_indices = (input_ids == self.assistant_idx).nonzero(as_tuple=True)[0]
        
        for eos_idx, assistant_idx in zip(eos_indices, assistant_indices):
            labels[eos_idx+1:assistant_idx+2] = self.ignore_id

        vqa_prepare = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=prepare['pixel_values'],
            images_seq_mask=images_seq_mask,
            images_emb_mask=images_emb_mask,
            sft_format=prepare['sft_format'],
            # **prepare,
            labels=labels
        )

        return vqa_prepare

    def inference_left_pad(self, prepare):
        if prepare['input_ids'].shape[0] > self.input_ids_max_len_for_seg:
            prepare['input_ids'] = prepare['input_ids'][:self.input_ids_max_len_for_seg]
        input_ids_len = prepare['input_ids'].shape[0]
        
        input_ids = torch.full((self.input_ids_max_len_for_seg,), self.pad_id).long()
        attention_mask = torch.zeros((self.input_ids_max_len_for_seg,)).long()
        images_seq_mask = torch.zeros((self.input_ids_max_len_for_seg,)).bool()
        images_emb_mask = torch.ones((1, self.num_image_tokens)).bool()

        # left-padding
        delta_len = self.input_ids_max_len_for_seg - input_ids_len
        input_ids[delta_len:] = torch.LongTensor(prepare['input_ids'])
        images_seq_mask[delta_len:] = prepare['input_ids'] == self.image_id
        attention_mask[delta_len:] = 1

        pad_prepare = BatchedVLChatProcessorOutput(
            input_ids=input_ids.unsqueeze(0),
            attention_mask=attention_mask.unsqueeze(0),
            pixel_values=prepare['pixel_values'].unsqueeze(0),
            images_seq_mask=images_seq_mask.unsqueeze(0),
            images_emb_mask=images_emb_mask.unsqueeze(0),
            sft_format=[prepare['sft_format']]
        )
        # print('input_ids', input_ids.shape, input_ids)
        # print('attention_mask', attention_mask.shape, attention_mask)
        # print('images_seq_mask', images_seq_mask.shape, images_seq_mask)
        # print('images_emb_mask', images_emb_mask.shape, images_emb_mask)
        # print(pad_prepare)
        # assert 1==2
        return pad_prepare

    def eval_left_pad(self, prepare):
        if prepare['input_ids'].shape[0] > self.input_ids_max_len_for_seg:
            prepare['input_ids'] = prepare['input_ids'][:self.input_ids_max_len_for_seg]
        input_ids_len = prepare['input_ids'].shape[0]
        
        input_ids = torch.full((self.input_ids_max_len_for_seg,), self.pad_id).long()
        attention_mask = torch.zeros((self.input_ids_max_len_for_seg,)).long()
        images_seq_mask = torch.zeros((self.input_ids_max_len_for_seg,)).bool()
        images_emb_mask = torch.ones((1, self.num_image_tokens)).bool()

        # left-padding
        delta_len = self.input_ids_max_len_for_seg - input_ids_len
        input_ids[delta_len:] = torch.LongTensor(prepare['input_ids'])
        images_seq_mask[delta_len:] = prepare['input_ids'] == self.image_id
        attention_mask[delta_len:] = 1

        pad_prepare = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=prepare['pixel_values'],
            images_seq_mask=images_seq_mask,
            images_emb_mask=images_emb_mask,
            sft_format=[prepare['sft_format']]
        )
        # print('input_ids', input_ids.shape, input_ids)
        # print('attention_mask', attention_mask.shape, attention_mask)
        # print('images_seq_mask', images_seq_mask.shape, images_seq_mask)
        # print('images_emb_mask', images_emb_mask.shape, images_emb_mask)
        # print(pad_prepare)
        # assert 1==2
        return pad_prepare
