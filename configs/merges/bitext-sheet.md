# Which intents need the same procedure? (bitext)

Below is every intent of the dataset with example customer messages. Group the intents that a support agent would resolve **with the same steps**: the same information to collect, the same checks and the same actions. An intent that needs its own procedure stays alone. Judge the procedure, not the topic: in a hotel, 'what time is check-out?' and 'please extend my stay' share a topic but need different steps.

Write the groups into `configs/merges/bitext.json`, e.g. `"groups": [["intent_a", "intent_b"]]`, fill in `"annotator"`, and set `"blind": true` only if you have not seen any experiment result.

## cancel_order (ORDER)

- problems with cancelling purchase {{Order Number}}
- I have a probllem with canceling order {{Order Number}}
- I ordered some item, cancel purchase {{Order Number}}
- can you help me cancelling purchase {{Order Number}}?
- could you help me cancelling purchase {{Order Number}}?

## change_order (ORDER)

- update purchase {{Order Number}}
- could I switch something of order {{Order Number}}?
- how od i edit purchase {{Order Number}}
- help with adding several items to purchase {{Order Number}}
- can ya help me to change an article of purchase {{Order Number}}

## change_shipping_address (SHIPPING)

- troubles modifying address
- I need assistance modifying my shipping address
- how to correct the shipping address
- where can I update the shipping address?
- i need assistance modifying the delivery address

## check_cancellation_fee (CANCEL)

- I want help to see the cancellation charges
- where to see the termination charges
- will ushow me the early terminarion charges
- I can't find anything about the cancellation charge
- i do not know what i have to do to see the early exit fees

## check_invoice (INVOICE)

- checking invoices from 10 purchases ago
- see the invoice #12588
- i do not know how i can look for the invoice from {{Person Name}}
- see my bills from {{Person Name}}
- see bills from {{Person Name}}

## check_payment_methods (PAYMENT)

- I need to see your available payment options, how to do it?
- need assistance seeing ur available payment methods
- assistance to see what payment options are allowed
- i do not know what i need to do to list ur payment methods
- I do not know how I can check the accepted payment methods

## check_refund_policy (REFUND)

- I'm trying to see ur reimbursement policy
- can ya help me to check ur reimbursement policy
- help me seeing in which cases can I request to be reimbursed
- I need to check your reimbursement policy , help me
- how could I check your money back policy?

## complaint (FEEDBACK)

- want help to file a customer reclamation against ur business
- help me making a complaint against  your company
- lodging consumer claim against your company
- what do I need to do to lodge a claim against your company?
- help lodging a consumer reclamation against your business

## contact_customer_service (CONTACT)

- I try to see what hours customer service aailable is
- I'm trying to get in touch with bloody customer service
- where can I check what hourw I can call customer support?
- I don't know what to do to speak with customer assistance
- I want assistance speaking to customer support

## contact_human_agent (CONTACT)

- I don't know what to do to chat with somebody
- i do not know how to speak with a person
- i do not know what to do to contact a live agent
- I don't know how to contact a person
- assistance to talk to somebody

## create_account (ACCOUNT)

- creating account
- where do I open a different bloody premium account?
- can you help me open a platinum account for my dad?
- i want help to create a different damn platinum account
- create {{Account Category}} account

## delete_account (ACCOUNT)

- removing pro account
- I do not know what I need to do to remove my gold account
- could uhelp me to close the goddamn {{Account Type}} account
- i want aswistance to close a {{Account Category}} account
- I don't need my fucking {{Account Category}} account, I want to close it

## delivery_options (DELIVERY)

- can I place an order from {{Delivery City}}?
- I need assistance to check the shipping methods
- I try to check what shipping methods I can choose
- I want to see what shipment methods are there, I need help
- how do I check what shipment options you offer?

## delivery_period (DELIVERY)

- how to see when will my purchase arrive?
- how do i see how long it takes for my delivery to arrive
- need assistance seeing how soon can i expect my article
- help me seeing how soon can i expect my article
- help me check how long it takes for the package to arrive

## edit_account (ACCOUNT)

- I need assistance changing the user information
- modifu details on {{Account Type}} account
- need to correct the info included on my user profile
- I want to modify the user data, I need help
- help to correct the information included on my user

## get_invoice (INVOICE)

- I do't know how to download my bills from {{Person Name}}
- what do i need to do to get the bill #85632
- get invoice from last month
- I do not know how I could download the invoice #85632
- I do not know what I have to do to get my invoice #37777

## get_refund (REFUND)

- refund {{Currency Symbol}}{{Refund Amount}}
- wqhere to obtain rebates of money
- I do not know what to do to get a compensation
- i do not know how to get a refund of my money
- how can I obtain my money back?

## newsletter_subscription (SUBSCRIPTION)

- i want help unsubscribing to the company newsletter
- I need help canceling my subscription to the newsletter
- I have got to cancel my subscription to your newsletter
- how can i subscribe to the corporate newsletter
- I want to know about my company newsletter subscription

## payment_issue (PAYMENT)

- can uhelp me report problems with payments
- I do not know how to infgorm of payment problems
- where to report errors with online payment?
- assistance to inform of issues with payments
- reporting issues with online payments

## place_order (ORDER)

- I have to earn a damn product , how could I do it?
- I want to acquire an item, can I get some help ?
- i dont know what i need to do to buy some products
- I don't know what to do to shop some goddamn items
- i have got to order several of ur product

## recover_password (ACCOUNT)

- I don't know how to restore my user account pwd
- I forgot my user password, help me to reset it
- could you help me retrieve the password of my user account?
- I want ot retrieve the access key of my user account
- can you help me resetting my key?

## registration_problems (ACCOUNT)

- how do i report sign-up problems
- can you help me notify of errors with sign-up?
- i want assistance to notify of an issue with reegistrations
- can you help me to report a problem with signup?
- i want assistance to inform of issues with registrations

## review (FEEDBACK)

- assistance to leave a comment about ur services
- i have to leave a fucking comment could i get some help
- review for a service
- assistance writing a comment for your products
- I do not know how I can submit my feedback for your products

## set_up_shipping_address (SHIPPING)

- I have troubles submittng the shipping address
- help me enter an new shipping address
- can you help me submitting the secondary shipping address?
- how do I enter a secondary delivery address?
- awnna set my shipping address up

## switch_account (ACCOUNT)

- use freemium account
- i do not know what to do to switch to the {{Account Type}} account
- I need hepp using the standard account
- switch to  {{Account Category}} account
- I have to use the pro profile, I need assistance

## track_order (ORDER)

- need assistance to see the eta of purchase {{Order Number}}
- order {{Order Number}} status
- can ya help me to check the ETA of the order {{Order Number}}
- tracking order {{Order Number}}
- how can i check the status of purchase {{Order Number}}

## track_refund (REFUND)

- i expect a compensation of {{Currency Symbol}}{{Refund Amount}}
- can you help me see my reimbursement status?
- I expect a restitution of {{Currency Symbol}}{{Refund Amount}}
- I cannot see the status of my compensation
- help knowing if there is anything new on the restitution
