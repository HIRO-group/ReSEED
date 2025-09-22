import copy
from openai import OpenAI
from anthropic import Anthropic
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
import torch as th
from reseed.modelling.utils import save_metrics_to_csv
from reseed.personal_keys import ANTHROPIC_API_KEY, OPENAI_API_KEY
import time


class ICLPrompting:
    def __init__(self, model_name, dataset):
        """
        Initialize the ICL prompting class.
        
        Args:
            model: The GPT-4 model instance
            tokenizer: The tokenizer for processing text
        """
        self.model_type = ""
        if model_name in ['gpt-4o', 'gpt-4o-mini', 'o1-mini', 'o1']:
            self.model_name = model_name
            self.client = OpenAI(api_key=OPENAI_API_KEY)
            self.model_type = "openai"
        elif model_name in ['claude-3-7-sonnet-20250219', 'claude-sonnet-4-0']:
            self.model_name = model_name
            self.client = Anthropic(
                api_key=ANTHROPIC_API_KEY
            )
            self.model_type = "anthropic"
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=th.float16, device_map="auto")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model_type = "hf"

        self.dataset = dataset

        self.examples = []
        self.system_prompt = (
            "You are tasked to solve sequential reasoning problems in which you will be given an initial state and a sequence of actions. "
            "Your job is to predict the final state after the sequence of actions is applied to the initial state. "
            "You will be given a list of examples that you can use to learn how to solve the problem. "
            "You must match the output format of the final state exactly. "
            "You will be graded on the exact accuracy of your predictions. "
        )

        self.system_prompt += f"\n\nExpected output format:\n{self.dataset.output_format}"
        
        self.system_role = 'developer' if self.model_type == "openai" else 'system'
        self.max_new_tokens = 2000 if self.model_type in ["openai", "anthropic"] else int(self.dataset.max_labels_text_len * 10)  # 10% more tokens for the model to play with

    def format_examples(self, input_texts, output_texts):
        """
        Format the messages including examples and the current query.
        
        Args:
            text (str): The input text to process
            
        Returns:
            list: List of message dictionaries for the OpenAI API
        """
        if self.model_type == "anthropic":
            # Anthropic includes system prompt as an argument rather than in the messages
            messages = []
        else:
            messages = [{"role": self.system_role, "content": self.system_prompt}]
        
        # Add examples as conversation pairs
        for i, (input_text, output_text) in enumerate(zip(input_texts, output_texts)):
            messages.append({"role": "user", "content": f"---Example {i+1}---\nInitial State and Actions:\n{input_text}"})
            messages.append({"role": "assistant", "content": f"Final State:\n{output_text}"}) # <Reasoning...>\n\n
        
        return messages
    
    def format_instance(self, input_text):
        """
        Format the query for the model.
        """
        return {"role": "user", "content": f"---Problem---\nInitial State and Actions:\n{input_text}\n\n"}

    def prompt(self, messages):
        """
        Generate a response using the model with in-context examples.
        
        Args:
            text (str): The input text to process
            
        Returns:
            str: The model's response
        """
        if self.model_type == "openai":
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_completion_tokens=self.max_new_tokens
            )
            answer = response.choices[0].message.content
        elif self.model_type == "anthropic":
            response = self.client.messages.create(
                model=self.model_name,
                system=self.system_prompt,
                messages=messages,
                max_tokens=self.max_new_tokens,
                thinking={'type': 'disabled'},
            )
            answer = response.content[0].text
        else:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = self.tokenizer([text], return_tensors="pt").to('cuda')

            generated_ids = self.model.generate(**model_inputs, max_new_tokens=self.max_new_tokens)
            # Remove the input tokens from the generated tokens
            generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]

            answer = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        pick_next_line = False
        for line in answer.split('\n'):
            if line.startswith('Final State:'):
                pick_next_line = True
            elif pick_next_line:
                answer = line.strip()
                break

        return answer

    def evaluate_model(self):
        """
        Evaluate the model on the dataset.
        """
        if self.model_type == "hf":
            self.model.eval()
        cut_off = 10 if 'house' in self.dataset.name else 20
        metrics = {}
        with th.no_grad():
            # Get N random training examples for ICL
            input_texts, output_texts = self.dataset.get_in_context_examples()

            example_messages = self.format_examples(input_texts, output_texts)

            # Evaluate on eval splits
            for split in self.dataset.eval_splits:
                i = 0

                self.dataset.set_split(split)
                dl = DataLoader(self.dataset, batch_size=1, shuffle=True, num_workers=0)

                for batch in dl:
                    input_texts = self.dataset.tokenizer.batch_decode(batch['text']['input'], skip_special_tokens=True)
                    output_texts = self.dataset.tokenizer.batch_decode(batch['text']['labels'], skip_special_tokens=True)

                    for input_text, output_text in zip(input_texts, output_texts):
                        output_text = output_text.strip()
                        input_prompt = copy.deepcopy(example_messages)
                        input_prompt.append(self.format_instance(input_text))
                        answer = self.prompt(input_prompt)
                        answer = answer[:len(output_text)]
                        m = self.dataset.get_eval_metrics([answer], [output_text], f'{split}_')
                        for k, v in m.items():
                            metrics[k] = metrics.get(k, 0) + v
                        
                        i += 1
                        if i >= cut_off:
                            break
                    if i >= cut_off:
                        break

        return metrics


if __name__ == "__main__":
    from reseed.arguments import get_arguments
    from reseed.modelling.utils import get_tokenizer, set_all_seeds
    from text_traj_datasets.house_dataset.house_dataset import HOUSEDataset
    from text_traj_datasets.cubes_dataset.cubes_dataset import CUBESDataset
    from text_traj_datasets.abcds_dataset.abcds_dataset import ABCDsDataset

    args, exp_name_suffix = get_arguments()
    set_all_seeds(args.seed)
    tokenizer = get_tokenizer(args)

    evaluate = True
    if args.dataset == 'abcds':
        dataset = ABCDsDataset(tokenizer, args)
    elif args.dataset == 'cubes':
        dataset = CUBESDataset(tokenizer, args)
    elif args.dataset == 'house':
        dataset = HOUSEDataset(tokenizer, args)

    for model_name in ["claude-3-7-sonnet-20250219"]: #:["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "gpt-4o-mini", "gpt-4o", "claude-3-7-sonnet-latest", "claude-sonnet-4-0"]:
        icl_prompting = ICLPrompting(model_name=model_name, dataset=dataset)
        metrics = icl_prompting.evaluate_model()
        print(metrics)
        exp_name = f'{args.dataset}-none-icl_prompting-{model_name}-none-s{args.seed}'
        args.n_samples = 10
        save_metrics_to_csv(metrics, exp_name, args)

